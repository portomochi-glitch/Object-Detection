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
merged with rotated NMS. Evaluation is DOTA-style on full images. Also included: complex → TIFF conversion,
a pluggable foundation-model backbone, SAR-specific augmentation and SAR artifact robustness studies.
Models export to ONNX / TensorRT for Jetson.

```
              native image + pixel spacing (CLI / GeoTIFF / SICD / sidecar json)
                                     │
 train:  resample to each of [0.1, 0.15, 0.25, 0.35, 0.5] m ─► 512² tiles, 90 % overlap ─► YOLO-OBB
 test:   resample to chosen spacing ─► 512² tiles, 50 % overlap ─► detect ─► drop cut boxes ─► rotated NMS
                                     ─► map back to native pixels ─► DOTA txt / GeoJSON / PNG ─► mAP
```

## Install
```bash
git clone <your-remote>/Object-Detection.git && cd Object-Detection/sar-vehicle-obb
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"           # core + rasterio, sarpy, gdown, pytest
pytest -q                         # unit tests
```
GPU training: install the CUDA build of PyTorch first (pytorch.org). Docker: `docker/Dockerfile`
(x86 GPU) and `docker/Dockerfile.jetson`.

## Google Colab
Keep the repo in Google Drive (`My Drive/Work/Object Detection/sar-vehicle-obb`, or upload `sar-vehicle-obb.zip` to My Drive), open `notebooks/colab_sarvd.ipynb` in Colab (GPU runtime) and run
top to bottom: installs, downloads SIVED, trains YOLO26s / native / RTMDet-R / CFAR, benchmarks, exports ONNX.
Runs are saved to `MyDrive/sarvd_runs/` (configs: `configs/colab.yaml`, `configs/bench_colab.yaml`).
`notebooks/colab_sarvd_scene.ipynb` repeats this on a **scene-grouped** SIVED split (no ground shared between
train/val/test; runs in `MyDrive/sarvd_runs/scene/`). See the SIVED split note in `docs/datasets.md`.

## Quick start
```bash
sarvd download sived --dest data/raw            # SIVED (1,044 chips, 12k rotated vehicle boxes)
sarvd prepare --clean                           # multi-scale tiles -> data/processed/sived_ms
sarvd train                                     # yolo26s-obb, SAR augmentation; -o key=value to override
sarvd eval -w runs/obb/sived_ms/weights/best.pt --target-spacing 0.15 0.25 0.35   # full-image mAP sweep
sarvd predict -w best.pt scene.tif --pixel-spacing 0.3 --target-spacing 0.25 --out runs/predict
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

## How your requirements map to the repo
| # | Requirement | Where |
|---|---|---|
| 1 | Pixel spacing as input | `--pixel-spacing 0.3` or `0.3,0.25` (row,col); otherwise read from GeoTIFF/SICD/sidecar json (`src/sarvd/io.py`) |
| 2 | Train multi-scale, test at selected spacing | `gsd.train_spacings`, `--target-spacing` (sweep several in `eval`) — `prepare.py`, `predict.py` |
| 3 | 512² tiles, 90 % train / 50 % test overlap, merge | `tiling.*` in config; `tiling.py`, rotated NMS in `geometry.py` |
| 4 | Open data (SIVED + more) | `sarvd download sived`; DOTA adapter for RSAR / Mix MSTAR / your own; see `docs/datasets.md` |
| 5 | TIFF / complex → TIFF | `sarvd convert` (sarpy/GDAL/tifffile, 7 remaps, multilook, spacing metadata) — `docs/conversion.md` |
| 6 | Artifacts: movers, sidelobes, RFI | `sarvd artifacts` / `sarvd robustness`; offline training aug — `docs/artifacts.md` |
| + | Your own / new SAR data → SIVED look | `scripts/harmonize_sar.py` (spacing, apodization, contrast fit, report) — `docs/new_data.md` |
| + | Own foundation-model backbone | `backbone:` config, `configs/fm_example.yaml` — `docs/training.md` |
| + | Augmentation (scale, rotation, SAR-specific) | `train.hyp` + `sar_aug` — `docs/training.md` |
| + | Framework comparison, offline, licensing | `sarvd bench`, `scripts/offline_bundle.sh`, `docs/frameworks.md` |

## Outputs
* `predict`: `<stem>.txt` (DOTA polygons + score), `<stem>.geojson` (map coordinates if georeferenced),
  `<stem>_det.png`.
* `eval`: `eval_summary.{md,csv}` per target spacing — mAP50, P/R/F1 at the operating threshold, best F1,
  AP per sensor (FARAD-Ka, FARAD-X, MiniSAR-Ku, MSTAR-X).
* `robustness`: `robustness_summary.{md,csv}` — mAP50 and ΔmAP vs clean for each artifact scenario.

## Layout
```
configs/        default.yaml (everything), artifacts.yaml (scenarios), fm_example.yaml
src/sarvd/      io, tiling, geometry (rotated IoU/NMS), labels, prepare, train, augment, predict,
                evaluate, robustness, artifacts, convert, bench, offline, cli, datasets/{sived,dota},
                engines/{ultralytics,native,mmrotate,cfar}, models/{fm_backbone,examples}
docs/           datasets, conversion, training (augmentation + FM backbone), artifacts, new_data, jetson
docker/ scripts/ tests/
```

## Notes and caveats
* **Licence:** Ultralytics is AGPL-3.0 (see `sarvd licenses` and docs/frameworks.md). For a product without
  licence fees use the `native` or `mmrotate` engine. Add your own LICENSE (MIT/Apache-2.0) for this repo.
* **SIVED's official split leaks:** 52 of its 71 FARAD/MiniSAR test chips share ground (and vehicles) with train
  chips of the same scene. Benchmarks also report `AP50@<s>{clean}` (overlapping test chips removed); for a new-scene number train on
  the scene-grouped split (`configs/colab_scene.yaml`). Details in `docs/datasets.md`.
* SIVED's xml gives *resolution*; MSTAR chips are ~0.202 m/px (see `docs/datasets.md`), configured in `spacing_by_source`.
* uint8 imagery is used as-is. Float, uint16 and complex inputs are mapped to uint8 with a dB percentile stretch
  (`normalize`). Keep the remap consistent between training and deployment data.

Citation for SIVED: Lin X. et al., "SIVED: A SAR Image Dataset for Vehicle Detection Based on Rotatable Bounding Box",
*Remote Sensing* 15(11):2825, 2023.
