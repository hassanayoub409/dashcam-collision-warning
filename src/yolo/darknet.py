"""YOLOv2 rebuilt in Keras from the official darknet `.cfg`, loading the official `.weights` file directly.

No converted model files are needed: the darknet weights are read once and copied into the Keras layers.
Batch normalization is folded into each convolution, so every darknet layer becomes one Conv2D (+ LeakyReLU).
"""
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ---------------------------------------------------------------- cfg parsing
def parse_cfg(path):
    """Read a darknet .cfg file into a list of {'type': section, key: value} dicts (strings)."""
    sections = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            sections.append({"type": line.strip("[]").strip()})
        else:
            key, value = (s.strip() for s in line.split("=", 1))
            sections[-1][key] = value
    return sections


def region_config(sections):
    """Anchors (in grid-cell units), class count and input size from the cfg."""
    net = sections[0]
    region = next(s for s in sections if s["type"] == "region")
    anchors = np.array([float(a) for a in region["anchors"].split(",")], dtype="float32").reshape(-1, 2)
    return {"anchors": anchors, "num_classes": int(region["classes"]),
            "input_size": (int(net["height"]), int(net["width"]))}


# ---------------------------------------------------------------- the reorg layer
class DarknetReorg(layers.Layer):
    """Darknet's `reorg` (stride 2) with its exact memory layout.

    It moves 2x2 spatial blocks into channels like `tf.nn.space_to_depth`, but darknet's C code orders the
    resulting channels differently. The official weights were trained with darknet's ordering, so it is
    reproduced here (tests/test_darknet.py checks it against a line-by-line port of darknet's `reorg_cpu`).
    The YAD2K port used in the course uses `space_to_depth`; on KITTI frames both give near-identical boxes.
    """

    def __init__(self, stride=2, **kwargs):
        super().__init__(**kwargs)
        self.stride = stride

    def call(self, x):
        s = self.stride
        shape = tf.shape(x)
        h, w, c = shape[1], shape[2], x.shape[-1]
        oc = c // (s * s)
        chw = tf.transpose(x, [0, 3, 1, 2])          # darknet stores images channel-first
        # darknet reads the (c, h, w) input buffer as an (oc, h*s, w*s) image and writes output channel
        # k = (dy*s + dx)*oc + c2 at pixel (j, i) from that image's pixel (j*s + dy, i*s + dx) ...
        a = tf.reshape(chw, [-1, oc, h, s, w, s])     # (b, c2, j, dy, i, dx)
        a = tf.transpose(a, [0, 3, 5, 1, 2, 4])       # (b, dy, dx, c2, j, i)
        # ... and the next layer reads that (c, h, w) buffer as (c*s*s, h/s, w/s)
        a = tf.reshape(a, [-1, c * s * s, h // s, w // s])
        return tf.transpose(a, [0, 2, 3, 1])

    def compute_output_shape(self, input_shape):
        b, h, w, c = input_shape
        s = self.stride
        return (b, None if h is None else h // s, None if w is None else w // s, c * s * s)

    def get_config(self):
        return {**super().get_config(), "stride": self.stride}


# ---------------------------------------------------------------- building the network
def build_model(sections):
    """Keras functional model for the conv / maxpool / route / reorg layers of a darknet cfg.

    Returns the model and, for every darknet convolution, (keras layer name, filters, size, batch_normalize),
    in file order, which is the order of the weights in the .weights file.
    """
    net = sections[0]
    inputs = keras.Input((int(net["height"]), int(net["width"]), int(net.get("channels", 3))), name="image")
    outputs, convs, x = [], [], inputs
    for i, sec in enumerate(sections[1:]):
        kind = sec["type"]
        if kind == "convolutional":
            filters, size = int(sec["filters"]), int(sec["size"])
            bn = int(sec.get("batch_normalize", 0)) == 1
            name = f"conv{i}"
            x = layers.Conv2D(filters, size, strides=int(sec.get("stride", 1)), padding="same",
                              use_bias=True, name=name)(x)   # bias holds the folded batch norm
            if sec.get("activation") == "leaky":
                x = layers.LeakyReLU(negative_slope=0.1, name=f"leaky{i}")(x)
            convs.append((name, filters, size, bn))
        elif kind == "maxpool":
            x = layers.MaxPooling2D(int(sec["size"]), int(sec["stride"]), padding="same", name=f"pool{i}")(x)
        elif kind == "route":
            idx = [int(v) for v in sec["layers"].split(",")]
            picked = [outputs[j if j >= 0 else i + j] for j in idx]
            x = picked[0] if len(picked) == 1 else layers.Concatenate(name=f"route{i}")(picked)
        elif kind == "reorg":
            x = DarknetReorg(int(sec["stride"]), name=f"reorg{i}")(x)
        elif kind == "region":
            x = outputs[-1]   # decoding happens outside the network (see decode.yolo_head)
        else:
            raise ValueError(f"Unsupported darknet layer type: {kind}")
        outputs.append(x)
    return keras.Model(inputs, x, name="yolov2"), convs


def load_darknet_weights(model, convs, weights_path):
    """Copy an official darknet .weights file into the model built by `build_model`.

    Darknet stores, per convolution: biases, then (if batch-normalized) scales, rolling mean and rolling
    variance, then the kernel as (out, in, h, w). Batch norm is folded into the kernel and bias exactly as
    darknet applies it at test time: y = scale * (conv(x) - mean) / (sqrt(var) + 1e-6) + bias.
    """
    with open(weights_path, "rb") as f:
        major, minor, _ = np.fromfile(f, dtype=np.int32, count=3)
        np.fromfile(f, dtype=np.int64 if major * 10 + minor >= 2 else np.int32, count=1)   # images seen
        data = np.fromfile(f, dtype=np.float32)
    pos = 0

    def take(n):
        nonlocal pos
        chunk = data[pos:pos + n]
        if chunk.size != n:
            raise ValueError(f"{weights_path} ended early: is it the file that matches this cfg?")
        pos += n
        return chunk

    for name, filters, size, bn in convs:
        layer = model.get_layer(name)
        in_ch = layer.input.shape[-1]
        bias = take(filters)
        if bn:
            scale, mean, var = take(filters), take(filters), take(filters)
        kernel = take(filters * in_ch * size * size).reshape(filters, in_ch, size, size).transpose(2, 3, 1, 0)
        if bn:
            factor = scale / (np.sqrt(var) + 1e-6)
            kernel = kernel * factor
            bias = bias - mean * factor
        layer.set_weights([kernel, bias])
    if pos != data.size:
        raise ValueError(f"{data.size - pos} unused values left in {weights_path}: cfg and weights do not match.")


def load_yolo(cfg_path, weights_path):
    """Build the network from the cfg and load the weights. Returns (model, region config)."""
    sections = parse_cfg(cfg_path)
    model, convs = build_model(sections)
    load_darknet_weights(model, convs, weights_path)
    return model, region_config(sections)
