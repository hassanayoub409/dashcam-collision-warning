"""The Keras rebuild of darknet. Run from the repo root:  python -m pytest -q"""
import numpy as np
import pytest
import tensorflow as tf

from src.yolo.darknet import DarknetReorg, build_model, load_darknet_weights, parse_cfg

TINY_CFG = """
[net]
width=16
height=16
channels=3
[convolutional]
batch_normalize=1
filters=4
size=3
stride=1
activation=leaky
[maxpool]
size=2
stride=2
[convolutional]
filters=8
size=1
stride=1
activation=linear
[route]
layers=-3
[reorg]
stride=2
[route]
layers=-1,-3
[region]
anchors = 1,1, 2,2
classes=1
num=2
"""


def reorg_cpu_reference(x_chw, stride):
    """Line-by-line port of darknet's reorg_cpu(..., forward=0), as called by forward_reorg_layer."""
    c, h, w = x_chw.shape
    x, out = x_chw.ravel(), np.empty(x_chw.size, x_chw.dtype)
    out_c = c // (stride * stride)
    for k in range(c):
        for j in range(h):
            for i in range(w):
                in_index = i + w * (j + h * k)
                c2, offset = k % out_c, k // out_c
                w2, h2 = i * stride + offset % stride, j * stride + offset // stride
                out_index = w2 + w * stride * (h2 + h * stride * c2)
                out[in_index] = x[out_index]
    return out.reshape(c * stride * stride, h // stride, w // stride)   # how the next layer reads the buffer


def test_reorg_matches_darknet_c_code():
    x = np.random.default_rng(0).normal(size=(8, 6, 6)).astype("float32")      # (c, h, w)
    expected = reorg_cpu_reference(x, 2)
    got = DarknetReorg(2)(tf.constant(x.transpose(1, 2, 0)[None])).numpy()[0]   # NHWC in and out
    assert got.shape == (3, 3, 32)
    assert np.array_equal(got.transpose(2, 0, 1), expected)


def test_reorg_is_not_space_to_depth():
    x = tf.constant(np.arange(2 * 4 * 4 * 8, dtype="float32").reshape(2, 4, 4, 8))
    assert not np.array_equal(DarknetReorg(2)(x).numpy(), tf.nn.space_to_depth(x, 2).numpy())


def _write(tmp_path, cfg):
    path = tmp_path / "tiny.cfg"
    path.write_text(cfg)
    return path


def test_builds_routes_and_shapes(tmp_path):
    model, convs = build_model(parse_cfg(_write(tmp_path, TINY_CFG)))
    assert model.output_shape == (None, 8, 8, 4 * 4 + 8)            # reorg(4 ch -> 16 ch @ 8x8) + conv 8 ch
    assert [c[1:] for c in convs] == [(4, 3, True), (8, 1, False)]


def test_weight_loading_folds_batch_norm(tmp_path):
    model, convs = build_model(parse_cfg(_write(tmp_path, TINY_CFG)))
    rng = np.random.default_rng(1)
    bias, scale, mean, var = (rng.uniform(0.5, 1.5, 4).astype("float32") for _ in range(4))
    k1 = rng.normal(size=(4, 3, 3, 3)).astype("float32")             # darknet order (out, in, h, w)
    b2, k2 = rng.normal(size=8).astype("float32"), rng.normal(size=(8, 4, 1, 1)).astype("float32")
    path = tmp_path / "tiny.weights"
    with open(path, "wb") as f:
        np.array([0, 2, 0], "int32").tofile(f)
        np.array([0], "int64").tofile(f)
        for a in (bias, scale, mean, var, k1, b2, k2):
            a.tofile(f)
    load_darknet_weights(model, convs, path)

    x = rng.normal(size=(1, 16, 16, 3)).astype("float32")
    conv = tf.nn.conv2d(x, k1.transpose(2, 3, 1, 0), 1, "SAME").numpy()
    expected = scale * (conv - mean) / (np.sqrt(var) + 1e-6) + bias    # darknet's test-time batch norm
    expected = np.where(expected > 0, expected, 0.1 * expected)
    got = tf.keras.Model(model.input, model.get_layer("leaky0").output)(x).numpy()
    assert np.allclose(got, expected, atol=1e-4)


def test_wrong_weights_file_is_rejected(tmp_path):
    model, convs = build_model(parse_cfg(_write(tmp_path, TINY_CFG)))
    path = tmp_path / "short.weights"
    with open(path, "wb") as f:
        np.array([0, 2, 0], "int32").tofile(f)
        np.array([0], "int64").tofile(f)
        np.zeros(10, "float32").tofile(f)
    with pytest.raises(ValueError):
        load_darknet_weights(model, convs, path)
