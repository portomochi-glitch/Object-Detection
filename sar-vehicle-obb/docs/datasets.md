# Open datasets for SAR land-vehicle detection

| Dataset | Labels | Vehicles | Pixel spacing | Format / access | Use here |
|---|---|---|---|---|---|
| **SIVED** (Lin et al., *Remote Sensing* 2023) | Rotated boxes (DOTA txt + VOC xml) | 12,013 in 1,044 chips (512²) | FARAD Ka/X & MiniSAR Ku 0.1 m; MSTAR X ~0.202 m/px (0.3 m res.) | `sarvd download sived` (GitHub LFS, Google Drive fallback) | **Primary** train/val/test. Built-in adapter |
| **RSAR** (Zhang et al., CVPR 2025) | Rotated boxes, 6 classes incl. **Car** and **Tank** | ~9.6k car + ~9.5k tank train instances | Mixed sources (unknown per image) | github.com/zhasion/RSAR | Extra vehicle data: keep car/tank, `format: dota`, `pixel_spacing: null` (native only) |
| **SARDet-100K** (NeurIPS 2024) | Horizontal boxes (COCO), 6 classes incl. Car, Tank | – | Mixed | github.com/zcablii/SARDet_100K | Pre-training / source of RSAR; HBB only |
| **Mix MSTAR** (Liu et al., *Remote Sensing* 2023) | Rotated boxes, 20 fine-grained vehicle classes | 5,392 in 100 scenes (~1478×1784) | ~0.3 m (MSTAR chips blended into clutter scenes) | github.com/TheGreatTreatsby/Mix-MSTAR-mmrotate | Large-scene test of tiling+merge; map all classes → `vehicle` |
| **ATRNet-STAR** (2025) | Classification + horizontal boxes, 40 vehicle types | ~194k samples | 0.12–0.15 m, X & Ku, quad-pol | see arXiv 2501.13354 | Chips for copy-paste / FM pre-training |
| **MSTAR** (AFRL / SDMS) | Class labels (chips), no boxes | 10 classes | 0.3 m res, ~0.202 m/px, **complex** | sdms.afrl.af.mil (registration) | Complex chips for artifact studies, chip-pasting |
| **Umbra Open Data** | Unlabeled | many parking lots / ports | 0.16–1 m; SICD, SIDD, GEC, CPHD | `aws s3 ls --no-sign-request s3://umbra-open-data-catalog/` (CC BY 4.0) | Real **complex** test scenes; label a small set yourself |
| **Capella Open Data** | Unlabeled | – | ~0.3–1 m; SICD, SLC, GEO, GEC | `aws s3 ls --no-sign-request s3://capella-open-data/data/` | Same as Umbra |

Notes
* Sentinel-1 / most public C-band data (5–20 m) cannot resolve cars; vehicles need ≲0.5 m pixel spacing.
* SIVED's xml stores **resolution**, not spacing. Measured vehicle lengths in its MSTAR chips (~38 px ≈ 7.6 m)
  match 0.202 m/px, so `configs/default.yaml` uses `spacing_by_source: {MSTAR: 0.202, FARAD: 0.1, MiniSAR: 0.1}`.
* SIVED chips are 512×512 so the 90 % overlap mainly matters for upsampled scales and your own large scenes;
  smaller-than-tile resampled chips are shelf-packed (no resizing) onto 512² canvases.
* Respect each dataset's licence (MSTAR has distribution limits; Umbra/Capella CC BY 4.0 require attribution).

## SIVED's official split shares ground between train and test
SIVED was split per 512² chip, but its FARAD and MiniSAR chips are **overlapping cuts of a few large scenes**,
and neighbouring cuts landed on both sides of the split. `scripts/sived_leak_check.py` finds image pairs that
share ground, two ways, each verified by the correlation (NCC) of the whole overlapping region:
* **scan:** phase correlation of every pair of images of the same sensor (NCC ≥ 0.90);
* **vehicles:** every labelled vehicle is matched against all others of the same sensor; a near-identical
  vehicle patch (NCC ≥ 0.95) proposes a shift, kept if the background agrees (NCC ≥ 0.60). This catches the
  large shifts the scan misses (about 45 % of all pairs) and cuts with a different gain.

An independent check (`scripts/sived_split_verify.py`: SIFT features + RANSAC transform for every image pair,
verified by NCC; it recovers all pairs above) found **175 more** - mostly small overlaps at chip edges and
repeat passes over the same ground (~99 % overlap, NCC 0.6-0.7) - plus 10 pairs where a test vehicle and its
surroundings match a train/val chip. All are in `configs/splits/sived_overlap_report.json` (`found_by`).

Result: 579 overlapping pairs; shared area 3-100 % of a chip, median 37 %.

| Sensor | Official test images sharing ground with train/val | Test vehicles in them | Left in the clean subset |
|---|---|---|---|
| FARAD | **51 of 61** | 582 of 618 | 10 images, 36 vehicles |
| MiniSAR | **9 of 10** | 96 of 100 | 1 image, 4 vehicles |
| MSTAR | 0 of 32 | 0 of 512 | 32 images, 512 vehicles |

So official-split scores for FARAD / MiniSAR (and the val mAP used to pick `best.pt`) are optimistic: many
test vehicles were seen in training. Two ways to handle it:

1. **Clean subset of the official split** (no retraining): the benchmark also reports `AP50@<s>{clean}` and
   `AP50@<s>{clean}[<sensor>]`, computed on the same detections without the images listed in
   `configs/splits/sived_test_overlap.txt` (`subsets:` in the bench config). Useful for MSTAR and as a sanity
   check, but too few FARAD / MiniSAR vehicles remain for a reliable number.
2. **Scene-grouped split** (retrain): overlapping images are joined into clusters (at most 21 images) and whole
   clusters are assigned to train / val / test, keeping each sensor's official proportions of **both** images
   and vehicles (FARAD 498 / 62 / 61 images, 4,662 / 580 / 571 vehicles; MiniSAR 80 / 10 / 10 images,
   826 / 103 / 103 vehicles; MSTAR keeps its official split). Checked against all 579 pairs: no shared ground
   across splits, and no test vehicle whose near-identical twin (NCC >= 0.95) in train/val also has matching
   surroundings. (The first version of this split, before the SIFT pairs, still leaked: 28 of 61 FARAD and
   4 of 10 MiniSAR test images; its runs are kept as `sarvd_runs/scene_leaky_split`.) Use `configs/colab_scene.yaml` +
   `configs/bench_colab_scene.yaml` (or `notebooks/colab_sarvd_scene.ipynb`); for a local config add
   `split_file: configs/splits/sived_scene_split.json` to the SIVED source and give it its own `data.root`.
   Scores on this split are not comparable with published SIVED numbers, but they estimate performance on
   new ground.

Regenerate (≈30 min CPU for the scan; `--pairs` reuses the scanned pairs of an earlier report and takes ~20 s):
```
python scripts/sived_leak_check.py data/raw/SIVED --out configs/splits
python scripts/sived_leak_check.py data/raw/SIVED --out configs/splits --pairs configs/splits/sived_overlap_report.json --seed 1
```
Overlaps that contain no labelled vehicle and that the scan misses can remain; they share background only.

3. **Leave one sensor out** (closest stand-in for "new data from a different sensor"): `python
   scripts/make_loso_split.py MiniSAR` puts all 100 MiniSAR (Sandia, Ku band) images in test and trains on FARAD +
   MSTAR (their scene-split test images move to train). `configs/colab_loso_minisar.yaml` (baseline) and
   `configs/colab_loso_minisar_robust.yaml` (+ robustness augmentation), compared by
   `configs/bench_colab_loso_minisar.yaml`; the scene-split models are added for reference and scored on the
   `{scene_test}` subset (the 10 MiniSAR images they did not train on).
4. **Closing the new-sensor gap** (`configs/bench_colab_minisar_adapt.yaml`, chain script in its header):
   * *harmonisation only, no labels*: `scripts/harmonize_testset.py` harmonises the MiniSAR test images to
     **FARAD** statistics (never `all`, which contains MiniSAR) and writes a test manifest the bench reads via
     an engine `cfg: {data: {root: ...}}`;
   * *a few labels*: `scripts/make_fewshot_split.py MiniSAR --ks 5 10 20` moves k MiniSAR images (one per scene,
     never a test scene, nested) to train; `configs/colab_loso_minisar_fewshot.yaml` fine-tunes the robust LOSO
     model on them next to the full training set (`data.repeat_train` repeats the k images to ~15 % of the tiles);
   * compared on `{fair}`: the 51 MiniSAR images that share no ground with any few-shot training image.

   Result (robust YOLO26s, AP50 on `{fair}` at 0.15 / 0.25 m): as is 0.69 / 0.67; harmonised 0.68 / 0.61 (no
   gain - MiniSAR is already 8-bit display data, and the 0.5 m spacing harmonise picks from texture is the worst,
   0.24); + 5 labelled images (21 vehicles) 0.76 / 0.76; + 10 (47) 0.82 / 0.76; + 20 (158) **0.88 / 0.86**. On the 10
   scene-split test images + 20 labels reach 0.95 / 0.91, matching the robust model trained on all MiniSAR (0.95 /
   0.88).

## Adding a DOTA-layout dataset
```
data/raw/MyData/{train,val,test}/images/*.png|tif
data/raw/MyData/{train,val,test}/labelTxt/*.txt      # x1 y1 x2 y2 x3 y3 x4 y4 class difficult
```
```yaml
data:
  sources:
    - {name: sived, format: sived, path: data/raw/SIVED}
    - {name: mydata, format: dota, path: data/raw/MyData, pixel_spacing: 0.3}   # or [row, col]; null = unknown
  class_map: {Car: vehicle, Tank: vehicle, T72: vehicle}   # anything unmapped & not in classes is dropped
```
A DOTA `gsd:` header line or a sidecar `<image>.json` with `pixel_spacing_row/col` also works per image.
