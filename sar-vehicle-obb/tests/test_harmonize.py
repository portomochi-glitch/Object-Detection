import json

import cv2
import numpy as np

from sarvd.harmonize import (QS, analyse_spectrum, build_reference, fit_window, harmonize, point_pslr_db,
                             reweight_spectrum, texture_stats)


def test_fit_window_recovers_known_mapping():
    rng = np.random.default_rng(0)
    d = rng.gumbel(0, 6, 200_000)
    dq = np.percentile(d - np.median(d), QS)
    a0, b0, g0 = 8.0, 40.0, 1.1
    ref_q = 255 * np.clip((dq + a0) / (a0 + b0), 0, 1) ** g0
    f = fit_window(dq, ref_q)
    est = 255 * np.clip((dq + f["a"]) / (f["a"] + f["b"]), 0, 1) ** f["gamma"]
    assert np.abs(est - ref_q).max() < 2.5


def _point_target(n=256, frac=0.7, window=None):
    w = np.zeros(n)
    nb = int(n * frac)
    w[:nb] = 1.0 if window is None else window(nb)
    w = np.roll(w, -nb // 2)
    f = np.fft.fftfreq(n) * 0.3
    spec = np.outer(w, w) * np.exp(-2j * np.pi * np.add.outer(f, f))
    return np.fft.fftshift(np.fft.ifft2(spec)).astype(np.complex64)


def test_reweight_lowers_sidelobes_of_unweighted_data_only():
    pt = _point_target()
    assert analyse_spectrum(pt, 0)["flatness"] > 0.8
    before = point_pslr_db(np.abs(pt))
    out, info = reweight_spectrum(pt.copy(), mode="auto")
    assert info["rows"]["applied"] == "taylor" and info["cols"]["applied"] == "taylor"
    assert before > -15 and point_pslr_db(np.abs(out)) < -25
    _, info2 = reweight_spectrum(_point_target(window=np.hamming), mode="auto")
    assert info2["rows"]["applied"] is None and info2["cols"]["applied"] is None


def test_texture_acf_sees_oversampling():
    rng = np.random.default_rng(1)
    white = rng.normal(100, 20, (256, 256)).astype(np.float32)
    smooth = cv2.GaussianBlur(white, (0, 0), 1.5)
    tw, ts = texture_stats(white), texture_stats(smooth)
    assert ts["acf_half_row"] > tw["acf_half_row"] + 0.5 and ts["acf_half_col"] > tw["acf_half_col"] + 0.5


def test_harmonize_end_to_end(tmp_path):
    rng = np.random.default_rng(2)
    root = tmp_path / "SIVED"
    (root / "ImageSets/images/train").mkdir(parents=True)
    (root / "ImageSets/labelTxt/train").mkdir(parents=True)
    for i in range(6):
        amp = rng.rayleigh(1.0, (256, 256))
        u8 = np.clip((20 * np.log10(amp) + 30) / 50 * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(str(root / f"ImageSets/images/train/FARAD_{i}.jpg"), u8)
        (root / f"ImageSets/labelTxt/train/FARAD_{i}.txt").write_text("10 10 55 10 55 30 10 30 vehicle 0\n")
    ref = build_reference(root, spacings=(0.1, 0.2))
    assert abs(ref["vehicle_m"]["all"]["length_p50"] - 4.5) < 0.2
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(json.dumps(ref))
    new = tmp_path / "new"
    new.mkdir()
    cx = (rng.rayleigh(37.0, (300, 320)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (300, 320)))).astype(np.complex64)
    np.save(new / "scene.npy", cx)
    (new / "scene.npy.json").write_text(json.dumps({"pixel_spacing_row": 0.1, "pixel_spacing_col": 0.1}))
    out = tmp_path / "out"
    rep = harmonize([new], ref_path, out, apodize="none")
    side = json.loads((out / "images/scene.png.json").read_text())
    assert side["pixel_spacing_row"] == 0.1 and side["detector_spacing"] in (0.1, 0.2)
    assert cv2.imread(str(out / "images/scene.png"), cv2.IMREAD_GRAYSCALE).shape == (300, 320)
    assert rep["compare"]["verdict"]["quantiles"] in ("good", "ok")
    # reuse the fit for a later image
    rep2 = harmonize([new], ref_path, tmp_path / "out2", apodize="none", params_from=out / "harmonize_report.json")
    assert rep2["fit"] == rep["fit"] and rep2["detector_spacing"] == rep["detector_spacing"]
