import numpy as np
import pytest

from sarvd.artifacts import amplitude_to_display, apply_scenario, display_to_amplitude
from sarvd.augment import SarPhotometric
from sarvd.evaluate import evaluate
from sarvd.geometry import clip_poly_to_window, nms_rotated, poly_to_xywhr, probiou, transform_polys, xywhr_to_poly
from sarvd.io import parse_spacing, to_uint8
from sarvd.labels import Objects
from sarvd.tiling import ShelfPacker, extract_tile, resample_to_spacing, tile_grid, tile_starts


def box(cx, cy, w=40, h=20, a=0.3):
    return xywhr_to_poly(np.array([[cx, cy, w, h, a]]))[0]


def test_parse_spacing():
    assert parse_spacing("0.3") == (0.3, 0.3)
    assert parse_spacing("0.3,0.25") == (0.3, 0.25)
    assert parse_spacing(None) is None


def test_tile_starts_cover_and_overlap():
    s = tile_starts(2000, 512, 0.9)
    assert s[0] == 0 and s[-1] == 2000 - 512
    assert max(np.diff(s)) <= 52
    s5 = tile_starts(2000, 512, 0.5)
    assert np.diff(s5)[0] == 256
    assert tile_starts(300, 512, 0.5) == [0]
    assert len(tile_grid(1000, 1000, 512, 0.5)) == 9


def test_extract_tile_pads():
    t = extract_tile(np.ones((100, 700), np.uint8), 0, 600, 512)
    assert t.shape == (512, 512) and t[:100, :100].all() and not t[100:].any() and not t[:, 100:].any()


def test_resample_and_labels_roundtrip():
    img = np.zeros((512, 512), np.uint8)
    out, sy, sx = resample_to_spacing(img, (0.1, 0.1), 0.25)
    assert out.shape == (205, 205) and abs(sy - 205 / 512) < 1e-9
    p = box(100, 100)[None]
    back = transform_polys(transform_polys(p, sy, sx), 1 / sy, 1 / sx)
    assert np.allclose(back, p, atol=1e-3)


def test_clip_poly():
    p = box(10, 50, 40, 20, 0.0)
    assert clip_poly_to_window(p, 0, 0, 512, 512, 0.5) is not None  # 75 % visible
    assert clip_poly_to_window(p, 25, 0, 512, 512, 0.5) is None      # < 50 % visible


def test_probiou_and_nms():
    a = np.array([[50, 50, 40, 20, 0.3]])
    assert probiou(a, a)[0, 0] > 0.99
    polys = np.stack([box(100, 100), box(102, 101), box(300, 300)])
    keep = nms_rotated(polys, np.array([0.9, 0.8, 0.7]), 0.3)
    assert sorted(keep.tolist()) == [0, 2]
    keep2 = nms_rotated(polys, np.array([0.9, 0.8, 0.7]), 0.3, method="probiou")
    assert sorted(keep2.tolist()) == [0, 2]
    x = poly_to_xywhr(box(100, 100, 40, 20, 0.3)[None])[0]
    assert abs(max(x[2], x[3]) - 40) < 0.1


def test_shelf_packer():
    pk = ShelfPacker(tile=512)
    outs = [pk.add(np.full((200, 200), i, np.uint8), box(50, 50)[None], [0]) for i in range(7)]
    outs = [o for o in outs if o is not None] + [pk.flush()]
    assert len(outs) == 2 and len(outs[0][1]) == 4


def test_eval_perfect_and_miss():
    gt = Objects(np.stack([box(100, 100), box(300, 300)]), ["vehicle"] * 2, np.zeros(2, bool))
    det = gt.copy()
    det.scores = np.array([0.9, 0.8], np.float32)
    r = evaluate({"a": det}, {"a": gt}, ["vehicle"])
    assert r["mAP"] == pytest.approx(1.0)
    det1 = det.subset([0])
    r = evaluate({"a": det1}, {"a": gt}, ["vehicle"])
    assert r["mAP"] == pytest.approx(0.5)


def test_display_roundtrip():
    u8 = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.array_equal(amplitude_to_display(display_to_amplitude(u8)), u8)


def test_to_uint8_complex():
    rng = np.random.default_rng(0)
    cx = (rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))).astype(np.complex64)
    u = to_uint8(cx)
    assert u.dtype == np.uint8 and u.max() == 255


@pytest.mark.parametrize("steps", [
    [{"type": "moving_targets", "fraction": 1.0, "shift_px": 20, "defocus_px": 10}],
    [{"type": "strong_scatterers", "n": 2, "sir_db": 45, "window": "rect"}],
    [{"type": "strong_scatterers", "n": 2, "sir_db": 45, "window": "taylor"}],
    [{"type": "rfi", "kind": "mixed"}],
    [{"type": "azimuth_ambiguity"}],
    [{"type": "thermal_noise"}],
])
def test_artifacts_run(steps):
    rng = np.random.default_rng(0)
    img = rng.integers(60, 120, (256, 300)).astype(np.uint8)
    gt = Objects(np.stack([box(100, 100), box(200, 150)]), ["vehicle"] * 2, np.zeros(2, bool))
    out, g2 = apply_scenario(img, gt, steps, seed=1)
    assert out.shape == img.shape and out.dtype == np.uint8 and len(g2) == 2
    if steps[0]["type"] == "moving_targets":
        assert np.allclose(np.abs(g2.polys[:, :, 0] - gt.polys[:, :, 0]), 20, atol=1e-3) or (g2.polys[:, :, 0] == 299).any()


def test_sidelobe_level():
    """Rect window -> first sidelobe ~ -13 dB; taylor much lower."""
    from sarvd.artifacts import _add_psf

    rng = np.random.default_rng(0)
    for win, lo, hi in (("rect", -15, -11), ("taylor", -60, -25)):
        cx = np.zeros((256, 256), np.complex64)
        _add_psf(cx, 128, 128, 1.0, 0.5, win, rng, patch=256)
        cut = 20 * np.log10(np.abs(cx[128]) + 1e-12)
        side = cut[128 + 3:128 + 30].max()
        assert lo < side < hi, (win, side)


def test_sar_photometric():
    aug = SarPhotometric({"speckle": {"p": 1}, "blur": {"p": 1}, "jpeg": {"p": 1}})
    lab = {"img": np.full((64, 64, 3), 120, np.uint8)}
    out = aug(lab)["img"]
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8 and out.std() > 0


def test_workers_auto_resolves_to_cpu_count(tmp_path):
    import os
    from sarvd.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("train: {workers: auto}\nnative: {workers: 3}\nmmrotate: {workers: AUTO}\n")
    cfg = load_config(p)
    n = min(8, os.cpu_count() or 2)
    assert cfg["train"]["workers"] == n and cfg["mmrotate"]["workers"] == n and cfg["native"]["workers"] == 3
    assert load_config(p, ["native.workers=auto"])["native"]["workers"] == n


def _aug_cfg(**on):
    from sarvd.augment import DEFAULTS
    cfg = {k: dict(v, p=0.0) for k, v in DEFAULTS.items() if isinstance(v, dict)}
    for k, v in on.items():
        cfg[k] = dict(DEFAULTS[k], **v)
    return cfg


def test_sar_aug_all_off_is_identity():
    from sarvd.augment import SarPhotometric
    img = np.random.default_rng(0).integers(0, 256, (64, 64)).astype(np.uint8)
    assert np.array_equal(SarPhotometric(_aug_cfg()).apply_gray(img), img)


def test_self_sidelobes_make_a_cross():
    from sarvd.artifacts import psf_1d
    from sarvd.augment import SarPhotometric
    img = np.full((128, 128), 60, np.uint8)
    img[64, 64] = 250
    aug = SarPhotometric(_aug_cfg(sidelobes={"p": 1.0, "pslr_db": [-10, -10], "oversample": [2, 2],
                                             "thr_db": [15, 15], "axes": ["both"]}))
    out = aug.apply_gray(img).astype(int)
    h, core = psf_1d(2.0)
    d = int(np.argmax(np.abs(h - core))) - len(h) // 2
    d = abs(d)
    assert out[64, 64 + d] > 150 and out[64 + d, 64] > 150          # first sidelobe along both axes
    assert out[64, 64 + d] > out[64 + d, 64 + d] + 20               # off-axis much weaker -> '+' shape
    assert np.abs(out[:20, :20] - 60).max() <= 1                    # far clutter untouched
    assert out[64, 64] >= 245


def test_ambiguity_and_alias_change_image():
    from sarvd.augment import SarPhotometric
    img = np.full((128, 128), 40, np.uint8)
    img[60:68, 60:68] = 255
    amb = SarPhotometric(_aug_cfg(ambiguity={"p": 1.0, "aasr_db": [-12, -12], "offset_frac": [0.25, 0.25]}))
    out = amb.apply_gray(img)
    assert out.shape == img.shape and int(out.max()) == 255 and (out > 60).sum() > 64  # ghosts appear
    ali = SarPhotometric(_aug_cfg(alias={"p": 1.0, "factor": [2.0, 2.0]}))
    noisy = np.random.default_rng(1).integers(0, 256, (128, 128)).astype(np.uint8)
    assert not np.array_equal(ali.apply_gray(noisy), noisy)


def test_new_scenarios_keep_shape_and_labels():
    img = np.random.default_rng(2).integers(20, 120, (96, 128)).astype(np.uint8)
    img[40:44, 50:60] = 250
    objs = Objects(np.array([[[50, 40], [60, 40], [60, 44], [50, 44]]], np.float32), ["vehicle"], np.zeros(1, bool))
    for steps in ([{"type": "self_sidelobes", "pslr_db": -12}], [{"type": "resample_alias", "factor": 2.0}]):
        out, o2 = apply_scenario(img, objs, steps, seed=0)
        assert out.shape == img.shape and out.dtype == np.uint8 and len(o2) == 1


def test_mmrotate_export_drops_sliver_boxes(tmp_path):
    import cv2
    from sarvd.engines.mmrotate_engine import yolo_tiles_to_dota
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "images" / split / "t.png"), np.zeros((100, 100), np.uint8))
        (tmp_path / "labels" / split / "t.txt").write_text(
            "0 0.10 0.10 0.30 0.10 0.30 0.20 0.10 0.20\n"      # 20 x 10 px vehicle -> kept
            "0 0.50 0.50 0.70 0.50 0.70 0.505 0.50 0.505\n")   # 20 x 0.5 px sliver -> dropped
    (tmp_path / "dataset.yaml").write_text(f"path: {tmp_path.as_posix()}\ntrain: images/train\nval: images/val\nnames: [vehicle]\n")
    out = yolo_tiles_to_dota(tmp_path / "dataset.yaml")
    lines = (out / "train" / "annfiles" / "t.txt").read_text().split("\n")
    assert len([ln for ln in lines if ln.strip()]) == 1 and lines[0].startswith("10.0 10.0 30.0 10.0")


def test_bench_configs_reference_known_scenarios_and_loso_split_is_clean():
    import json
    import yaml
    from pathlib import Path
    from sarvd.artifacts import EFFECTS
    sc = yaml.safe_load(Path("configs/artifacts.yaml").read_text())["scenarios"]
    assert all(step["type"] in EFFECTS for steps in sc.values() for step in steps)
    for b in Path("configs").glob("bench*.yaml"):
        rob = (yaml.safe_load(b.read_text()).get("tasks") or {}).get("robustness") or {}
        assert set(rob.get("scenarios") or []) <= set(sc), b
    loso = json.loads(Path("configs/splits/sived_loso_minisar.json").read_text())
    scene = json.loads(Path("configs/splits/sived_scene_split.json").read_text())
    assert set(loso) == set(scene)
    assert all((v == "test") == k.startswith("MiniSAR") for k, v in loso.items())


def test_fewshot_splits_are_nested_and_fair_images_share_no_scene():
    import json
    from pathlib import Path
    d = Path("configs/splits")
    scene = json.loads((d / "sived_scene_split.json").read_text())
    picked = {}
    for k in (5, 10, 20):
        s = json.loads((d / f"sived_loso_minisar_k{k}.json").read_text())
        picked[k] = {x for x, v in s.items() if x.startswith("MiniSAR") and v == "train"}
        assert len(picked[k]) == k and all(scene[x] != "test" for x in picked[k])
        assert all(v != "test" for x, v in s.items() if not x.startswith("MiniSAR"))
    assert picked[5] < picked[10] < picked[20]
    excl = {ln.strip() for ln in (d / "sived_loso_minisar_fewshot_exclude.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")}
    assert picked[20] <= excl
    pairs = json.loads((d / "sived_overlap_report.json").read_text())["pairs"]
    fair = {x for x in scene if x.startswith("MiniSAR")} - excl
    assert not any((p["a"] in fair and p["b"] in excl) or (p["b"] in fair and p["a"] in excl) for p in pairs)


def test_prepare_repeat_train_and_test_only(tmp_path):
    import json
    import cv2
    from sarvd.config import load_config
    from sarvd.prepare import prepare
    for split, names in (("train", ["new_a", "old_b"]), ("test", ["new_c"])):
        (tmp_path / "raw" / split / "images").mkdir(parents=True)
        (tmp_path / "raw" / split / "labelTxt").mkdir(parents=True)
        for n in names:
            cv2.imwrite(str(tmp_path / "raw" / split / "images" / f"{n}.png"), np.full((300, 300), 60, np.uint8))
            (tmp_path / "raw" / split / "labelTxt" / f"{n}.txt").write_text("100 100 140 100 140 120 100 120 vehicle 0\n")
    cfg = load_config(None, [f"data.root={(tmp_path / 'out').as_posix()}", "gsd.train_spacings=[0.1]",
                             "tiling.pack_small=false"])
    cfg["data"]["sources"] = [dict(format="dota", path=str(tmp_path / "raw"), pixel_spacing=0.1, name="new",
                                   splits={"train": "train", "test": "test"})]
    cfg["data"]["repeat_train"] = {"new": 3}
    prepare(cfg, clean=True)
    tiles = sorted(p.name for p in (tmp_path / "out" / "images" / "train").glob("*.png"))
    assert sum("new_a" in t for t in tiles) == 3 and sum("_r1_" in t for t in tiles) == 2  # both images repeat
    assert len(json.loads((tmp_path / "out" / "test_manifest.json").read_text())) == 1
    prepare(cfg, out=tmp_path / "out2", clean=True, test_only=True)
    assert not list((tmp_path / "out2" / "images" / "train").glob("*.png"))
    assert len(json.loads((tmp_path / "out2" / "test_manifest.json").read_text())) == 1
