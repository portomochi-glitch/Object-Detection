# Training: multi-scale, augmentation, custom backbones

## Multi-scale by pixel spacing
`gsd.train_spacings` (default 0.1, 0.15, 0.25, 0.35, 0.5 m): every training image is resampled from its native
spacing to each value (`max_upsample: 2.0` skips scales that would need >2× upsampling). Tiles are always exactly
512 px, so YOLO never rescales them and pixel spacing is preserved. At test time choose one spacing
(`--target-spacing`), or sweep several with `sarvd eval --target-spacing 0.15 0.25 0.35`.

Tiling: train 90 % overlap (stride 51 px), limited to `tile_oversample` × (image area / tile area) tiles per image
per scale so near-duplicates don't swamp the data; val/test 50 %. Objects clipped by a tile are kept if
≥ `min_visible` (50 %) of their area is inside. Inference drops boxes cut by an *interior* tile edge, then merges
all tiles with rotated polygon NMS.

## Augmentation
**Geometric** (Ultralytics, `train.hyp`):
| hyp | default | why |
|---|---|---|
| `scale` | 0.25 | ± zoom jitter on top of explicit GSD scales (robust to spacing metadata errors) |
| `degrees` | 10 | slight rotations; vehicles appear at all headings (try 180) |
| `translate` | 0.1 | |
| `fliplr` / `flipud` | 0.5 / 0.5 | azimuth mirror = opposite flight direction; range mirror = opposite look side |
| `mosaic` | 1.0 (off for last `close_mosaic` epochs) | context + small-object density |
| `shear`, `perspective`, `mixup`, `hsv_*` | 0 | not physical for SAR / gray imagery |

**SAR radiometric** (online, `sar_aug`, applied after mosaic/perspective via `SarOBBTrainer`):
speckle (Gamma, 1–4 looks), gain ±4 dB, contrast 0.8–1.25 (dB range), gamma 0.75–1.35 (remap LUT
variation), anisotropic blur (resolution/defocus along range or azimuth), noise floor (CNR 3–15 dB), JPEG 60–95.

**SAR physics** (offline, `augment_artifacts`): moving-target shift/smear, strong-scatterer sidelobes, RFI,
azimuth ambiguities, noise — see `docs/artifacts.md`.

Other ideas worth trying: copy-paste of vehicle chips (MSTAR / ATRNet-STAR) into clutter with their shadows,
rotate-in-90°-steps when azimuth convention doesn't matter, test-time augmentation (flip TTA).

## Your own foundation model as backbone
```yaml
backbone:
  factory: my_fm.build_encoder        # importable callable -> nn.Module
  kwargs: {arch: vit_base, img_size: 512}
  weights: /path/to/fm.pth            # optional: weights_prefix: "encoder.", weights_key: "model"
  in_chans: 1                         # FM takes 1-channel SAR (YOLO's replicated gray is averaged)
  mean: [0.5]                         # FM input normalisation (input is 0..1)
  std: [0.25]
  out_indices: [3, 5, 7, 11]          # which outputs to use (list/tuple/dict outputs)
  patch_size: 16                      # if the FM returns ViT tokens (B, N, C)
  num_prefix_tokens: 1                # CLS/register tokens to drop
  freeze: true                        # linear-probe; false = fine-tune everything
  neck_scale: s                       # YOLO26 neck/head width
```
`sarvd train -c configs/fm_example.yaml` (ResNet / tiny-ViT examples in `src/sarvd/models/examples.py`).
The wrapper resamples FM outputs to strides 8/16/32 (simple feature pyramid), probes channels with a dummy
pass and generates a YOLO26-OBB YAML (`runs/obb/<name>_fm_model.yaml`): FM → `Index` ×3 → 1×1 `Conv`
projections → SPPF/C2PSA → YOLO26 PAN neck → `OBB26` head.

Requirements: forward returns (B,C,H,W) map(s) or (B,N,C) tokens; your module must be importable wherever
`best.pt` is loaded (the checkpoint pickles it); for TensorRT/ONNX the forward must be traceable, and ViTs
need position embeddings that work at 512² (interpolate them in your factory if pre-trained at 224²).
Multi-GPU (DDP) works: the spec is passed to worker processes through environment variables.

## Resuming and continuing training (all engines)
Training state is checkpointed every epoch (written atomically, so a hard stop never corrupts it).
Re-running the same `sarvd train` command after an interruption **continues from the last saved epoch**.

| command | behaviour |
|---|---|
| `sarvd train ...` (= `--resume auto`) | unfinished run → continue; finished run → skip and return its best weights; no run → start |
| `--resume force` | must continue an unfinished run (error otherwise) |
| `--resume fresh` | move the old run to `<name>_old_<timestamp>` and start over |
| `--init-from path/to/best.pt` | **new** run warm-started from earlier weights (train longer with a new schedule, add data, change hyper-parameters) |

Per engine: Ultralytics resumes optimizer/EMA/epoch from `last.pt` (or `best.pt`); native saves model, optimizer,
LR schedule, AMP scaler, RNG, log and best score in `last.pt`; MMRotate checkpoints every epoch and uses
MMEngine auto-resume (`last_checkpoint`); CFAR records each evaluated grid point and skips them on restart.
`sarvd bench` continues an interrupted comparison in the same results folder (skips engines already
benchmarked); `--fresh` starts a new folder. Resuming keeps the original epochs/schedule; to train longer,
use `--init-from` with a higher `epochs`.

## Retrain / evaluate loop
```bash
sarvd prepare -o gsd.train_spacings=[0.2,0.3,0.5]        # rebuild data
sarvd train -o train.model=yolo26m-obb.pt train.epochs=200
sarvd eval -w runs/obb/sived_ms/weights/best.pt --target-spacing 0.2 0.3 0.5
sarvd robustness -w runs/obb/sived_ms/weights/best.pt --target-spacing 0.3
```
