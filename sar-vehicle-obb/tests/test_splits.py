"""SIVED re-split (split_file), clean-subset evaluation and the overlap / scene-split script."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sarvd.bench import _subsets
from sarvd.datasets import Item
from sarvd.datasets.sived import list_items
from sarvd.evaluate import run_eval
from sarvd.geometry import xywhr_to_poly
from sarvd.labels import Objects

ROOT = Path(__file__).resolve().parents[1]


def box(cx, cy, w=40, h=20, a=0.3):
    return xywhr_to_poly(np.array([[cx, cy, w, h, a]]))[0]


def dota_line(p, name="Vehicle"):
    return " ".join(f"{v:.1f}" for v in p.ravel()) + f" {name} 0"


def fake_sived(root: Path, layout: dict) -> None:
    for folder, stems in layout.items():
        (root / "ImageSets/images" / folder).mkdir(parents=True, exist_ok=True)
        (root / "ImageSets/labelTxt" / folder).mkdir(parents=True, exist_ok=True)
        for s in stems:
            cv2.imwrite(str(root / "ImageSets/images" / folder / f"{s}.jpg"), np.zeros((64, 64), np.uint8))
            (root / "ImageSets/labelTxt" / folder / f"{s}.txt").write_text(dota_line(box(30, 30)) + "\n")


def test_sived_split_file(tmp_path):
    fake_sived(tmp_path, {"train": ["FARAD_1", "FARAD_2"], "valid": ["FARAD_3"], "test": ["FARAD_4", "MSTAR_1"]})
    off = {it.image.stem: it.split for it in list_items({"path": tmp_path})}
    assert off == {"FARAD_1": "train", "FARAD_2": "train", "FARAD_3": "val", "FARAD_4": "test", "MSTAR_1": "test"}
    sf = tmp_path / "split.json"
    sf.write_text(json.dumps({"FARAD_1": "test", "FARAD_4": "train", "FARAD_3": "val"}))
    items = {it.image.stem: it for it in list_items({"path": tmp_path, "split_file": str(sf)})}
    assert {k: v.split for k, v in items.items()} == {
        "FARAD_1": "test", "FARAD_2": "train", "FARAD_3": "val", "FARAD_4": "train", "MSTAR_1": "test"}
    assert items["FARAD_4"].label.exists() and "test" in str(items["FARAD_4"].label)  # files stay put


class _Oracle:
    """Detector stub: perfect on images whose stem is in `good`, nothing elsewhere."""

    def __init__(self, gts, good):
        self.gts, self.good = gts, good

    def detect(self, img, target_spacing=None, normalize=None):
        stem = Path(img.path).stem
        if stem not in self.good:
            return Objects()
        o = self.gts[stem].copy()
        o.scores = np.full(len(o), 0.9, np.float32)
        return o


def test_run_eval_subsets(tmp_path):
    items, gts = [], {}
    for stem, src in (("A_1", "A"), ("A_2", "A"), ("B_1", "B")):
        img, lbl = tmp_path / f"{stem}.png", tmp_path / f"{stem}.txt"
        cv2.imwrite(str(img), np.zeros((128, 128), np.uint8))
        p = box(60, 60)
        lbl.write_text(dota_line(p, "vehicle") + "\n")
        gts[stem] = Objects(p[None].astype(np.float32), ["vehicle"], np.zeros(1, bool))
        items.append(Item(img, lbl, "test", None, src))
    det = _Oracle(gts, good={"A_1", "B_1"})  # misses A_2
    r = run_eval(det, items, tmp_path / "out", None, ["vehicle"], {}, save_vis=0,
                 subsets={"clean": {"A_2"}, "none": set()})
    assert r["mAP"] < 0.99                                     # one of three vehicles missed
    assert r["subsets"]["clean"]["mAP"] == pytest.approx(1.0)  # the missed image excluded
    assert r["subsets"]["clean"]["n_images"] == 2
    assert r["subsets"]["clean"]["per_source"] == {"A": pytest.approx(1.0), "B": pytest.approx(1.0)}
    assert r["subsets"]["none"]["mAP"] == pytest.approx(r["mAP"])


def test_bench_subsets_parsing(tmp_path):
    f = tmp_path / "ex.txt"
    f.write_text("# header\nFARAD_1\n\nMiniSAR_5  # note\n")
    s = _subsets({"subsets": {"clean": {"exclude": str(f)}, "x": {"exclude_stems": ["a"]}}})
    assert s == {"clean": {"FARAD_1", "MiniSAR_5"}, "x": {"a"}}
    assert _subsets({}) == {}


def _leak_module():
    spec = importlib.util.spec_from_file_location("sived_leak_check", ROOT / "scripts" / "sived_leak_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_leak_check_finds_overlap_and_groups(tmp_path):
    m = _leak_module()
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (512, 1100)).astype(np.uint8), (3, 3), 0)
    other = cv2.GaussianBlur(rng.integers(0, 255, (512, 512)).astype(np.uint8), (3, 3), 0)
    imgs = {
        "FARAD_1": dict(split="train", src="FARAD", im=scene[:, :512]),
        "FARAD_2": dict(split="test", src="FARAD", im=scene[:, 300:812]),   # 41 % shared with FARAD_1
        "FARAD_3": dict(split="test", src="FARAD", im=scene[:, 588:1100]),  # overlaps FARAD_2 only
        "FARAD_4": dict(split="test", src="FARAD", im=other),
    }
    edges = m.find_edges(imgs, ds=2, topk=3, min_ovl=0.05, thr=0.9)
    pairs = {(e["a"], e["b"]) for e in edges}
    assert ("FARAD_1", "FARAD_2") in pairs and ("FARAD_2", "FARAD_3") in pairs
    assert not any("FARAD_4" in p for p in pairs)
    groups = m.clusters(list(imgs), edges)
    assert sorted(len(g) for g in groups) == [1, 3]
    split = m.grouped_split(groups, {"train": 0.5, "val": 0.25, "test": 0.25}, seed=0)
    assert len({split[k] for k in ("FARAD_1", "FARAD_2", "FARAD_3")}) == 1  # whole cluster together


def test_leak_check_vehicle_anchored_overlap(tmp_path):
    """A large-shift overlap with a gain change is found through a shared vehicle; a vehicle pasted
    onto unrelated ground is rejected by the background check."""
    m = _leak_module()
    rng = np.random.default_rng(1)
    scene = cv2.GaussianBlur(rng.integers(0, 200, (512, 912)).astype(np.uint8), (3, 3), 0)
    cv2.rectangle(scene, (450, 190), (470, 230), 255, -1)                      # vehicle at x 460, y 210
    a = scene[:, :512]
    b = np.clip(255 * (scene[:, 400:].astype(np.float32) / 255) ** 1.1, 0, 255).astype(np.uint8)  # shift 400, gain
    c = cv2.GaussianBlur(rng.integers(0, 200, (512, 512)).astype(np.uint8), (3, 3), 0)
    c[194:226, 44:76] = a[194:226, 444:476]                                     # same vehicle, other ground
    imgs = {}
    for stem, im, cx in (("FARAD_1", a, 460), ("FARAD_2", b, 60), ("FARAD_3", c, 60)):
        lbl = tmp_path / f"{stem}.txt"
        lbl.write_text(dota_line(box(cx, 210, 20, 40, 0.0)) + "\n")
        imgs[stem] = dict(split="train", src="FARAD", im=im, lbl=lbl, nveh=1)
    edges = m.vehicle_edges(imgs, min_ovl=0.0, thr=0.6)
    assert {(e["a"], e["b"]) for e in edges} == {("FARAD_1", "FARAD_2")}
    assert edges[0]["overlap"] == pytest.approx(112 / 512, abs=0.01)


def test_grouped_split_balances_images_and_vehicles():
    m = _leak_module()
    rng = np.random.default_rng(0)
    groups = [[f"g{i}_{j}" for j in range(rng.integers(1, 5))] for i in range(300)]
    nveh = {k: int(rng.integers(0, 25)) for g in groups for k in g}
    frac = {"train": 0.8, "val": 0.1, "test": 0.1}
    split = m.grouped_split(groups, frac, seed=0, weights=(len, lambda g: sum(nveh[k] for k in g)))
    for g in groups:
        assert len({split[k] for k in g}) == 1
    n_img, n_veh = len(split), sum(nveh.values())
    for s, f in frac.items():
        assert sum(v == s for v in split.values()) / n_img == pytest.approx(f, abs=0.01)
        assert sum(nveh[k] for k, v in split.items() if v == s) / n_veh == pytest.approx(f, abs=0.01)
