# sar-vehicle-obb (`sarvd`)

Oriented-bounding-box (OBB) detection of **land vehicles in SAR imagery**, built on Ultralytics YOLO-OBB
(YOLO26 / YOLO11). Every step takes pixel spacing into account: the models are trained at several pixel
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
git clone <your-remote>/sar-vehicle-obb.git && cd sar-vehicle-obb
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"           # core + rasterio, sarpy, gdown, pytest
pytest -q                         # 18 unit tests
```
GPU training: install the CUDA build of PyTorch first (pytorch.org). Docker: `docker/Dockerfile`
(x86 GPU) and `docker/Dockerfile.jetson`.

## Quick start
```bash
sarvd download sived --dest data/raw            # SIVED (1,044 chips, 12k rotated vehicle boxes)
sarvd prepare --clean                           # multi-scale tiles -> data/processed/sived_ms
sarvd train                                     # yolo26s-obb, SAR augmentation; -o key=value to override
sarvd eval -w runs/obb/sived_ms/weights/best.pt --target-spacing 0.15 0.25 0.35   # full-image mAP sweep
sarvd predict -w best.pt scene.tif --pixel-spacing 0.3 --target-spacing 0.25 --out runs/predict
sarvd robustness -w best.pt --target-spacing 0.25                                 # SAR-artifact study
sarvd export -w best.pt --format engine --half --batch 8                          # on the Jetson
```

## How your requirements map to the repo
| # | Requirement | Where |
|---|---|---|
| 1 | Pixel spacing as input | `--pixel-spacing 0.3` or `0.3,0.25` (row,col); otherwise read from GeoTIFF/SICD/sidecar json (`src/sarvd/io.py`) |
| 2 | Train multi-scale, test at selected spacing | `gsd.train_spacings`, `--target-spacing` (sweep several in `eval`) — `prepare.py`, `predict.py` |
| 3 | 512² tiles, 90 % train / 50 % test overlap, merge | `tiling.*` in config; `tiling.py`, rotated NMS in `geometry.py` |
| 4 | Open data (SIVED + more) | `sarvd download sived`; DOTA adapter for RSAR / Mix MSTAR / your own; see `docs/datasets.md` |
| 5 | TIFF / complex → TIFF | `sarvd convert` (sarpy/GDAL/tifffile, 7 remaps, multilook, spacing metadata) — `docs/conversion.md` |
| 6 | Artifacts: movers, sidelobes, RFI | `sarvd artifacts` / `sarvd robustness`; offline training aug — `docs/artifacts.md` |
| + | Own foundation-model backbone | `backbone:` config, `configs/fm_example.yaml` — `docs/training.md` |
| + | Augmentation (scale, rotation, SAR-specific) | `train.hyp` + `sar_aug` — `docs/training.md` |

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
                evaluate, robustness, artifacts, convert, cli, datasets/{sived,dota}, models/{fm_backbone,examples}
docs/           datasets, conversion, training (augmentation + FM backbone), artifacts, jetson
docker/ scripts/ tests/
```

## Notes and caveats
* **Licence:** Ultralytics is AGPL-3.0. Internal R&D use is fine. If you distribute or serve a closed product
  built on it, you need either AGPL compliance or an Ultralytics Enterprise licence. Add your own LICENSE for this repo.
* SIVED's xml gives *resolution*; MSTAR chips are ~0.202 m/px (see `docs/datasets.md`), configured in `spacing_by_source`.
* uint8 imagery is used as-is. Float, uint16 and complex inputs are mapped to uint8 with a dB percentile stretch
  (`normalize`). Keep the remap consistent between training and deployment data.

Citation for SIVED: Lin X. et al., "SIVED: A SAR Image Dataset for Vehicle Detection Based on Rotatable Bounding Box",
*Remote Sensing* 15(11):2825, 2023.
