# sar-vehicle-obb (`sarvd`)

Oriented-bounding-box (OBB) detection of **land vehicles in SAR imagery**, with several interchangeable
detector frameworks behind one interface:

| engine | model | licence |
|---|---|---|
| `ultralytics` | YOLO26 / YOLO11-OBB | AGPL-3.0 (Enterprise licence available) |
| `native` | sarvd RotCenterNet (ResNet or **your foundation model** backbone) | your own code |
| `mmrotate` | Rotated RTMDet (tiny/s/m/l) | Apache-2.0 |
| `cfar` | classical CA-CFAR baseline | your own code |

`sarvd bench` compares them on accuracy, robustness and speed; everything runs and retrains **offline**
(see [docs/frameworks.md](docs/frameworks.md)). Every step takes pixel spacing into account: the models are trained at several pixel
spacings and tested at a spacing you choose. Large scenes are tiled at 512 px with overlap and the tiles are
merged with rotated NMS. Evaluation is DOTA-style on full images. **New, unseen data is harmonised to the
training data first** (spacing, sidelobes, contrast - [docs/new_data.md](docs/new_data.md)), then detected
and evaluated. Also included: complex → TIFF conversion, a pluggable foundation-model backbone, SAR-specific
augmentation and SAR artifact robustness studies. Models export to ONNX / TensorRT for Jetson.

```
              native image + pixel spacing (CLI / GeoTIFF / SICD / sidecar json)
                                     │
 train:  SIVED ─► resample to each of [0.1, 0.15, 0.25, 0.35, 0.5] m ─► 512² tiles, 90 % overlap ─► train
 new data: harmonise ─► (complex: apodize) ─► dB ─► anchored dB window fitted to SIVED ─► uint8 + spacing sidecar
           + report (contrast / texture / vehicle size vs SIVED) + recommended target spacing
 test:   resample to target spacing ─► 512² tiles, 50 % overlap ─► detect ─► drop cut boxes ─► rotated NMS
                                     ─► map back to native pixels ─► DOTA txt / GeoJSON / PNG ─► mAP
```

## Pixel spacing vs target spacing
Two different numbers, both in metres per pixel:

| | **pixel spacing** (`--pixel-spacing`) | **target spacing** (`--target-spacing`) |
|---|---|---|
| what | a property of *your image*: ground metres covered by one pixel, as delivered | a choice *you make*: the grid the detector looks at |
| where it comes from | sensor metadata (SICD, GeoTIFF), a sidecar json, or the CLI | one of the training spacings (0.1-0.5 m); `harmonize_sar.py` recommends one |
| if wrong | vehicles get the wrong size in metres → missed or false detections; fix this first | only efficiency / accuracy trade-off; any trained spacing works |

`sarvd` resamples every image from its pixel spacing to the target spacing before detecting, then maps the
boxes back to the native pixels. Example: a 4.5 m car in a 0.1 m/px image is 45 px long; at target spacing
0.25 m it is resampled to 18 px - the size the model saw in training at 0.25 m. Keep the pixel spacing *true*
(ground range, not slant range: `--ground` for SICD) and vary only the target spacing.

## Install
```bash
git lfs install                   # once per machine: trained models in weights/ are Git LFS files
git clone <your-remote>/Object-Detection.git && cd Object-Detection/sar-vehicle-obb
git lfs pull                      # only needed if git-lfs was installed after cloning
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"           # core + rasterio, sarpy, gdown, pytest
pytest -q                         # unit tests
```
GPU training: install the CUDA build of PyTorch first (pytorch.org). Docker: `docker/Dockerfile`
(x86 GPU) and `docker/Dockerfile.jetson`.

## Trained models
Ready-to-use detectors are in [`weights/`](weights/README.md) (Git LFS), so new data can be detected without retraining:

| file | use |
|---|---|
| `weights/yolo26s_robust.pt` (+ `.onnx`) | **default**: scene split + sidelobe / aliasing / ambiguity augmentation |
| `weights/yolo26s_minisar_k20.pt` | MiniSAR-like data: robust model fine-tuned on 20 labelled MiniSAR images |

```bash
sarvd predict -w weights/yolo26s_robust.pt my_scenes_h/images --target-spacing 0.25 --out runs/predict_new
```
Offline PC / Jetson: [docs/offline_inference.md](docs/offline_inference.md).

## Google Colab
Keep the repo in Google Drive (`My Drive/Work/Object Detection/sar-vehicle-obb`, or upload `sar-vehicle-obb.zip`
to My Drive), open a notebook in Colab (GPU runtime) and run top to bottom: installs, downloads SIVED, trains
YOLO26s / native / RTMDet-R / CFAR, benchmarks, exports ONNX. One GPU session at a time.

| notebook | split / training | runs in `MyDrive/` |
|---|---|---|
| `notebooks/colab_sarvd.ipynb` | official SIVED split (comparable with published numbers, but leaks - see caveats) | `sarvd_runs/` |
| `notebooks/colab_sarvd_scene.ipynb` | **scene-grouped** split: no ground shared between train/val/test | `sarvd_runs/scene/` |
| `notebooks/colab_sarvd_scene_robust.ipynb` | scene split + sidelobe / aliasing / ambiguity augmentation; benchmarks itself against the scene models | `sarvd_runs/scene_robust/` |

## Quick start: train and evaluate on SIVED
```bash
sarvd download sived --dest data/raw            # SIVED (1,044 chips, 12k rotated vehicle boxes)
sarvd prepare --clean                           # multi-scale tiles -> data/processed/sived_ms
sarvd train                                     # yolo26s-obb, SAR augmentation; -o key=value to override
sarvd eval -w runs/obb/sived_ms/weights/best.pt --target-spacing 0.15 0.25 0.35   # full-image mAP sweep
sarvd robustness -w best.pt --target-spacing 0.25                                 # SAR-artifact study
sarvd export -w best.pt --format engine --half --batch 8                          # on the Jetson

# other engines + comparison
sarvd train --engine native                     # own-code rotated CenterNet (ResNet18 default)
sarvd train --engine mmrotate -o mmrotate.size=s  # Apache-2.0 Rotated RTMDet
sarvd train --engine cfar                       # tune classical CFAR thresholds
sarvd bench -c configs/bench.yaml               # accuracy / robustness / speed table + plot
sarvd licenses                                  # licence table
```
Interrupted? Re-run the same command: training resumes from the last epoch (`--resume fresh` to restart,
`--init-from best.pt` to warm-start a new run); `sarvd bench` continues where it stopped.

## New / unseen data: harmonise first, then detect and evaluate
A model trained on SIVED expects SIVED's vehicle size in pixels, speckle texture and uint8 contrast. Data from
another sensor or processor differs in all three, so **always harmonise new data before `predict` / `eval`**.
Inputs: complex SICD / NITF / complex GeoTIFF / `.npy` (full treatment incl. sidelobe apodization), detected
amplitude, intensity or dB TIFF (`--kind db`), or uint8 images - see "Supported inputs" in `docs/new_data.md`.

```bash
# 0. once: SIVED reference statistics (already committed in configs/harmonize/) and a self-check
python scripts/harmonize_sar.py reference data/raw/SIVED
python scripts/harmonize_sar.py selftest  data/raw/SIVED

# 1. harmonise a representative batch (>= 10 scenes); prints the recommended target spacing
python scripts/harmonize_sar.py harmonize my_scenes/ --out my_scenes_h --ground --sived data/raw/SIVED \
       [--pixel-spacing 0.3] [--weights best.pt] [--labels my_labels/]

# 2. read the verdicts in my_scenes_h/harmonize_report.{json,png}; fix every BAD before going on
#    (wrong spacing / slant range first, then contrast, then texture)

# 3. detect / evaluate on the harmonised images at the recommended target spacing
sarvd predict -w best.pt my_scenes_h/images --target-spacing 0.25 --out runs/predict_my_scenes
sarvd eval -w best.pt --images my_scenes_h/images --labels my_labels/ --target-spacing 0.15 0.25 0.35

# later single images: reuse the fit instead of re-fitting
python scripts/harmonize_sar.py harmonize new_scene.ntf --out new_h --ground --params-from my_scenes_h/harmonize_report.json
```
What `harmonize` does (details and checks: [docs/new_data.md](docs/new_data.md)):
1. reads the true pixel spacing (metadata, sidecar, `--pixel-spacing`; `--ground` for slant-range SICD);
2. complex data: detects weak / no spectral weighting (strong sidelobes) and applies a Taylor window;
3. maps amplitude → dB → **anchored dB window** fitted so the uint8 statistics match SIVED at the detector
   spacing (log domain + fixed dB width + median anchor: robust to calibration and scene content);
4. picks the target spacing whose speckle texture matches SIVED best;
5. writes `images/<stem>.png` (uint8) + `<stem>.png.json` (pixel spacing, recommended target spacing, parameters) and a report
   comparing contrast, texture and - with `--labels` or `--weights` - vehicle size in metres with SIVED.

Tune on a labelled calibration subset and report on different images. If the remaining sidelobes / aliasing
still cost accuracy (`sarvd robustness`), train with `configs/colab_scene_robust.yaml`.

## How your requirements map to the repo
| # | Requirement | Where |
|---|---|---|
| 1 | Pixel spacing as input | `--pixel-spacing 0.3` or `0.3,0.25` (row,col); otherwise read from GeoTIFF/SICD/sidecar json (`src/sarvd/io.py`) |
| 2 | Train multi-scale, test at selected spacing | `gsd.train_spacings`, `--target-spacing` (sweep several in `eval`) — `prepare.py`, `predict.py` |
| 3 | 512² tiles, 90 % train / 50 % test overlap, merge | `tiling.*` in config; `tiling.py`, rotated NMS in `geometry.py` |
| 4 | Open data (SIVED + more) | `sarvd download sived`; DOTA adapter for RSAR / Mix MSTAR / your own; see `docs/datasets.md` |
| 5 | TIFF / complex → TIFF | `sarvd convert` (sarpy/GDAL/tifffile, 7 remaps, multilook, spacing metadata) — `docs/conversion.md` |
| 6 | Artifacts: movers, sidelobes, aliasing, RFI | `sarvd artifacts` / `sarvd robustness`; offline + online training aug — `docs/artifacts.md` |
| 7 | New / unseen data → SIVED look before eval | `scripts/harmonize_sar.py` (spacing, apodization, contrast fit, target spacing, report) — `docs/new_data.md` |
| + | Own labelled data (QGIS .shp / GeoJSON, GeoTIFF / SLC) → DOTA → eval | `scripts/gis_to_dota.py` — `docs/new_data.md` |
| + | Offline inference (Windows PC, Jetson) | exact install / harmonise / predict commands — `docs/offline_inference.md` |
| + | Own foundation-model backbone | `backbone:` config, `configs/fm_example.yaml` — `docs/training.md` |
| + | Augmentation (scale, rotation, SAR-specific) | `train.hyp` + `sar_aug` — `docs/training.md` |
| + | Framework comparison, offline, licensing | `sarvd bench`, `scripts/offline_bundle.sh`, `docs/frameworks.md` |

## Outputs
* `harmonize_sar.py harmonize`: `images/<stem>.png` + `.png.json` (detector inputs), `previews/`, `harmonize_report.{json,png}`.
* `predict`: `<stem>.txt` (DOTA polygons + score), `<stem>.geojson` (map coordinates if georeferenced),
  `<stem>_det.png`.
* `eval`: `eval_summary.{md,csv}` per target spacing — mAP50, P/R/F1 at the operating threshold, best F1,
  AP per sensor (FARAD-Ka, FARAD-X, MiniSAR-Ku, MSTAR-X).
* `robustness`: `robustness_summary.{md,csv}` — mAP50 and ΔmAP vs clean for each artifact scenario.

## Layout
```
configs/        default.yaml (everything), artifacts.yaml (scenarios), colab*.yaml, bench*.yaml,
                splits/ (SIVED overlap report + scene split), harmonize/ (SIVED reference statistics)
src/sarvd/      io, tiling, geometry (rotated IoU/NMS), labels, prepare, train, augment, predict,
                evaluate, robustness, artifacts, convert, harmonize, bench, offline, cli, datasets/{sived,dota},
                engines/{ultralytics,native,mmrotate,cfar}, models/{fm_backbone,examples}
scripts/        harmonize_sar.py, gis_to_dota.py, sived_leak_check.py, sived_split_verify.py, build_mmcv.sh, ...
docs/           datasets, conversion, training (augmentation + FM backbone), artifacts, new_data, jetson, offline_inference
weights/        released trained models (Git LFS) - see weights/README.md
docker/ notebooks/ tests/
```

## Notes and caveats
* **Licence:** Ultralytics is AGPL-3.0 (see `sarvd licenses` and docs/frameworks.md). For a product without
  licence fees use the `native` or `mmrotate` engine. Add your own LICENSE (MIT/Apache-2.0) for this repo.
* **SIVED's official split leaks:** 60 of its 71 FARAD/MiniSAR test chips share ground (and vehicles) with
  train/val chips of the same scene. Benchmarks also report `AP50@<s>{clean}` (overlapping test chips removed,
  but few remain); for a new-scene number train on the scene-grouped split (`configs/colab_scene.yaml`),
  verified with two independent overlap searches. Details in `docs/datasets.md`.
* SIVED's xml gives *resolution*; MSTAR chips are ~0.202 m/px (see `docs/datasets.md`), configured in `spacing_by_source`.
* `sarvd predict/eval` use uint8 images as-is and map float / uint16 / complex inputs with a simple per-image
  dB percentile stretch (`normalize`). That is fine for SIVED-like products; for any other sensor run
  `harmonize_sar.py` first so contrast, sidelobes and target spacing match the training data.

Citation for SIVED: Lin X. et al., "SIVED: A SAR Image Dataset for Vehicle Detection Based on Rotatable Bounding Box",
*Remote Sensing* 15(11):2825, 2023.
