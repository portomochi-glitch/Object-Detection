# Comparing detector frameworks (offline)

All engines share **the same prepared tiles, the same test manifest, and the same
resampling / tiling / border handling / rotated-NMS merging / DOTA AP evaluation**. Only the
detector differs, so the numbers are directly comparable.

| engine id | what it is | code licence | can you ship it closed-source? | offline training | Jetson path |
|---|---|---|---|---|---|
| `ultralytics` | YOLO26 / YOLO11-OBB (one-stage, NMS-free in YOLO26) | **AGPL-3.0** (+ paid Enterprise licence) | No, unless you buy a licence or release everything (incl. weights) under AGPL | yes (local `.pt`) | `sarvd export --format engine` on device |
| `native` | sarvd **RotCenterNet**: rotated CenterNet, ResNet or **your FM** backbone, no NMS | **your own** (this repo) + torchvision BSD-3 | Yes | yes | ONNX (dynamic batch) → onnxruntime-gpu TensorRT EP, or `trtexec` |
| `mmrotate` | **Rotated RTMDet** (tiny/s/m/l) via OpenMMLab (onedl fork) | **Apache-2.0** | Yes (keep LICENSE/NOTICE) | yes | MMDeploy (Apache-2.0) → TensorRT |
| `cfar` | classical CA-CFAR + morphology + size gating | **your own** | Yes | grid-search tuning | pure OpenCV, any CPU |

`sarvd licenses` prints the same table from code. **Not legal advice**; check with your legal team.

## Licensing notes
* **Ultralytics (AGPL-3.0).** The AGPL obligations are triggered by *distribution* or by letting others use
  it *over a network*; Ultralytics additionally states that internal business tools need an Enterprise
  licence, and treats custom-trained weights as AGPL. For purely personal/research use offline, AGPL lets you
  run and modify it freely. Keep it as the reference baseline; don't build a product on it without a licence.
* **MMRotate / MMDetection / MMCV / MMEngine / MMDeploy: Apache-2.0.** Permissive incl. commercial use and
  modification. Keep the licence and NOTICE files. Model-zoo checkpoints are published with the repos.
* **Native + CFAR (this repo).** You own the code; add a LICENSE of your choice (MIT or Apache-2.0
  suggested). Dependencies: PyTorch/torchvision BSD-3, OpenCV Apache-2.0, NumPy/SciPy BSD, shapely BSD,
  onnxruntime MIT, sarpy MIT, rasterio BSD, tifffile BSD.
* **Your foundation model.** Its weights' licence applies to every model fine-tuned from it.
* **TensorRT / JetPack.** NVIDIA proprietary but free to use and deploy on NVIDIA hardware under NVIDIA's licence.
* **Training data.** Weights inherit obligations from data terms: MSTAR (distribution-limited, AFRL/SDMS terms),
  Umbra & Capella open data (CC BY 4.0: attribution), SIVED (no licence stated in its repo; ask the authors
  before commercial use), RSAR/SARDet-100K (check repo terms; SARDet-100K paper is CC BY-NC-SA).

Considered but not wired in (yet):
* **LibreYOLO** (MIT core) - oriented-box *training* exists only for GTR (experimental) and YOLO-NAS-R (Deci's
  pretrained weights are proprietary); RT-DETRv2-OBB / RiO-DETRv2 are inference-only. Weights come from
  Hugging Face, which this build environment could not reach, so no adapter was tested. Easy to add later
  via the engine interface below.
* **RF-DETR** (Apache-2.0) - OBB support was an open pull request at the time of writing.

## Running a comparison
```bash
sarvd prepare --clean                               # shared tiles, once
sarvd bench -c configs/bench.yaml                   # trains missing engines, then evaluates all
sarvd bench -c configs/bench.yaml --only rcn_r18 cfar --no-train
```
`configs/bench.yaml` lists engines (`id`, `engine`, `weights`, optional `train:` overrides and per-engine `cfg:`
overrides) and tasks:

| task | measures | notes |
|---|---|---|
| `accuracy` | full-image AP50, P/R/F1 at the operating threshold, best F1, AP per sensor | one column per `target_spacings` value; `sources:` restricts to a sensor |
| `robustness` | AP50 per artifact scenario + mean ΔAP50 vs clean | scenarios from `configs/artifacts.yaml` |
| `speed` | ms per 512² tile at each batch size (model only), end-to-end seconds and Mpx/s for a `scene_px`² scene (tiling + inference + merge), peak GPU MB, params, weights MB | run on the target hardware (Jetson) for deployment numbers |

Outputs in `runs/bench/<timestamp>/`: `summary.md|csv|json`, `speed_vs_accuracy.png`, `licences.md`,
and per-engine folders with metrics, detections and visualisations.

Fairness tips: same `device` and `batch` for all; FP16 on for all GPU engines or none; time on an idle
machine; for Jetson numbers, run the bench on the Jetson with exported engines (`weights: best.engine`
for ultralytics, `best.onnx` for native with onnxruntime-gpu).

Cross-sensor generalisation: make a second data config whose `sources` exclude a sensor (e.g. train on
FARAD+MiniSAR only), `prepare` it to another `data.root`, and bench with `accuracy.sources: [MSTAR]`.

## Improving each engine offline
* **ultralytics**: `sarvd train --engine ultralytics -o train.model=offline/weights/yolo26s-obb.pt train.epochs=200`
* **native**: `sarvd train --engine native -o native.backbone=resnet50 native.backbone_weights=offline/torch/hub/checkpoints/resnet50-11ad3fa6.pth`;
  use your FM with `native.backbone=fm` and the `backbone:` section (see docs/training.md). Knobs: `neck_ch`,
  `head_ch`, `lr`, `epochs`; augmentation via `sar_aug` (+ flips / rot90 built in).
* **mmrotate**: `sarvd train --engine mmrotate -o mmrotate.size=m mmrotate.load_from=offline/weights/<rtmdet_r_m_dota>.pth`.
  On CPU the rotated-IoU loss falls back to KLD (CUDA op unavailable); on GPU the stock RTMDet-R recipe is used.
* **cfar**: `sarvd train --engine cfar` grid-searches `k_db`, `close_m`, `guard_m`, `train_m` on the val tiles
  (edit `grid` in `src/sarvd/engines/cfar.py` or `cfar.params` in the config).

## Adding another framework
Implement `sarvd.engines.base.Engine` (`load`, `predict(tiles, conf) -> [(polys, scores, cls)]`, optionally
`train`, `export`, `info`, a `license` record), register it in `sarvd/engines/__init__.py`, add an entry to
`configs/bench.yaml`. Tiles arrive as 512² uint8 gray arrays at the target pixel spacing (`self.spacing`).

## Offline installation
On a connected machine with the same OS/arch/Python: `scripts/offline_bundle.sh offline` (add
`BUILD_MMCV=1` to also compile mmcv for MMRotate). Copy `offline/` and the repo across, then
```bash
pip install --no-index --find-links offline/wheels -e ".[all]"
export SARVD_OFFLINE=1 SARVD_BUNDLE=$PWD/offline   # fail fast instead of touching the network
```
`SARVD_OFFLINE=1` sets `YOLO_OFFLINE`, `HF_HUB_OFFLINE`, `TORCH_HOME=<bundle>/torch` and a local Ultralytics
settings dir. All configs reference local weight paths.
