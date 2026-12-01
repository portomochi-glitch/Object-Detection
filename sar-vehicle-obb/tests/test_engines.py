import math

import numpy as np
import torch

from sarvd.engines import detect_engine, get_engine, licenses
from sarvd.engines.native import STRIDE, RotCenterNet, build_targets, decode, poly_to_ls
from sarvd.geometry import poly_to_xywhr, probiou, xywhr_to_poly


def _poly(cx, cy, L, S, t):
    return xywhr_to_poly(np.array([[cx, cy, L, S, t]]))[0]


def test_poly_to_ls_long_side_and_period():
    for t in (0.0, 0.4, 1.4, 2.9):
        cx, cy, L, S, tt = poly_to_ls(_poly(100, 80, 40, 16, t))
        assert abs(L - 40) < 1e-3 and abs(S - 16) < 1e-3
        assert abs(math.sin(2 * (tt - t))) < 1e-4  # same orientation modulo pi
    # short side first in the polygon still gives the long side
    p = _poly(50, 50, 40, 16, 0.3)[[1, 2, 3, 0]]
    assert abs(poly_to_ls(p)[2] - 40) < 1e-3


def test_targets_decode_roundtrip():
    """Encode boxes into dense targets, feed them back as 'perfect logits', decode."""
    polys = np.stack([_poly(101.3, 77.9, 40, 16, 0.6), _poly(300.2, 400.7, 30, 12, 2.5)])
    hm, reg, mask = build_targets(polys, [0, 0], 512, 1)
    logit = torch.from_numpy(np.where(hm >= 1.0, 10.0, -10.0)).float()[None]
    r = torch.from_numpy(reg)[None]
    P, S, C = decode(logit, r[:, 0:2], r[:, 2:4], r[:, 4:6], conf=0.5)[0]
    assert len(P) == 2
    iou = probiou(poly_to_xywhr(P), poly_to_xywhr(polys))
    assert iou.max(1).min() > 0.95


def test_model_shapes():
    m = RotCenterNet(nc=1, backbone="resnet18").eval()
    with torch.no_grad():
        hm, wh, ang, off = m(torch.zeros(2, 1, 256, 256))
    assert hm.shape == (2, 1, 256 // STRIDE, 256 // STRIDE) and wh.shape[1] == ang.shape[1] == off.shape[1] == 2


def test_cfar_finds_bright_vehicle():
    e = get_engine("cfar").load(None)
    e.spacing = 0.25
    rng = np.random.default_rng(0)
    tile = rng.integers(80, 110, (256, 256)).astype(np.uint8)
    tile[120:128, 100:120] = 250  # 5 m x 2 m bright target at 0.25 m/px
    P, S, C = e.predict([tile], conf=0.1)[0]
    assert len(P) >= 1
    c = P.mean(1)
    assert np.min(np.hypot(c[:, 0] - 110, c[:, 1] - 124)) < 4


def test_registry_and_licences():
    assert detect_engine("params.json") == "cfar"
    assert detect_engine(None) == "cfar"
    lic = licenses()
    assert "AGPL" in lic["ultralytics"].code and "Apache" in lic["mmrotate"].code


def test_check_weights_rejects_lfs_pointer(tmp_path):
    import pytest

    from sarvd.engines import check_weights

    ptr = tmp_path / "model.pt"
    ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 21000000\n")
    with pytest.raises(FileNotFoundError, match="git lfs pull"):
        check_weights(str(ptr))
    real = tmp_path / "real.pt"
    real.write_bytes(b"PK\x03\x04" + b"\0" * 2048)
    check_weights([str(real), None, "yolo26s-obb.pt"])  # real file, None and a not-yet-downloaded name pass
