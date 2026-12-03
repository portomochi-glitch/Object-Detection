# Released model weights (Git LFS)

The files in this folder are stored with **Git LFS**. After `git clone`, fetch them with:
```bash
git lfs install      # once per machine
git lfs pull         # downloads weights/*.pt, *.onnx and *.pth
```
For an offline Windows PC, `scripts\offline_pack.ps1` does this (plus all Python wheels); see `docs/offline_inference.md`.
TensorRT `.engine` files are not stored here: build them on each Jetson (`docs/offline_inference.md`).

| file | model | trained with | use it for |
|---|---|---|---|
| `yolo26s_robust.pt` | YOLO26s-OBB | scene split + sidelobe / aliasing / ambiguity augmentation (`configs/colab_scene_robust.yaml`) | **default** detector for new SAR scenes |
| `yolo26s_robust.onnx` | same, ONNX export | - | ONNX Runtime / TensorRT conversion |
| `yolo26s_minisar_k20.pt` | YOLO26s-OBB | robust model fine-tuned on 20 labelled MiniSAR images, 30 epochs (`configs/colab_loso_minisar_fewshot.yaml`) | MiniSAR-like data (AP50 0.67 -> 0.86 on MiniSAR) |
| `yolo26s_loso_minisar_robust.pt` | YOLO26s-OBB | robust augmentation, trained **without MiniSAR** (FARAD + MSTAR only, `configs/colab_loso_minisar_robust.yaml`) | start point for few-shot fine-tuning on a new sensor (`--init-from`, `configs/colab_loso_minisar_fewshot.yaml`); unseen-sensor baseline (MiniSAR AP50 0.67 at 0.25 m) |
| `rtmdet_r_s_ft_robust.pth` (+ `.py` config) | Rotated RTMDet-s (MMRotate) | DOTA-pretrained, fine-tuned on the scene split + robust augmentation, 72 epochs fp32 (`configs/colab_scene_robust.yaml`, `mmrotate.pretrained=dota`) | Apache-2.0 alternative to YOLO (AP50@0.25 0.896, mean stress dAP50 -0.08) |
| `rtmdet_r_s_robust.pth` (+ `.py` config) | Rotated RTMDet-s (MMRotate) | same data and augmentation, no DOTA pre-training | baseline (AP50@0.25 0.877) |

Predict with `--target-spacing 0.25`, e.g.
`sarvd predict -w weights/yolo26s_robust.pt <images> --target-spacing 0.25 --device 0 --out runs/predict_new`.
RTMDet needs MMRotate installed and its `.py` config kept next to the `.pth` (same name), e.g.
`sarvd predict -w weights/rtmdet_r_s_ft_robust.pth <images> --target-spacing 0.25 --device 0 --out runs/predict_rtmdet`.
The configs still name the Colab `data_root` / `work_dir`; prediction does not read them.

Source runs (Google Drive, `sarvd_runs/`) and SHA-256:

| file | source | sha256 |
|---|---|---|
| `yolo26s_robust.pt` | `scene_robust/obb/yolo26s/weights/best.pt` | `11e7f5acf86af5fc761c5a59dd913198bad3e223ddd28a8f733ea33919ee6f28` |
| `yolo26s_robust.onnx` | `scene_robust/obb/yolo26s/weights/best.onnx` | `4069ecc9de093f87410ec28ef5b03ffda4a7d5b39936552e52734e45d9f6fc5b` |
| `yolo26s_minisar_k20.pt` | `loso_minisar_fewshot/obb/yolo26s_k20/weights/best.pt` | `5576fb02875e3642fdd07a34071f3b0061c0dc60e11f9c5ba1725124b5e9b224` |
| `yolo26s_loso_minisar_robust.pt` | `loso_minisar_robust/obb/yolo26s/weights/best.pt` | `c486657ecf5c463f6f5878370ae5e0f39e3b7f1b5678788aad7b3f9361a4b580` |
| `rtmdet_r_s_ft_robust.pth` | `scene_robust/mmrotate/rtmdet_r_s_ft/weights/best.pth` (epoch 72) | `351a03e19a50d220c6b92e67e0654d95edfe01bfff2833f94861ab809054ded7` |
| `rtmdet_r_s_robust.pth` | `scene_robust/mmrotate/rtmdet_r_s/weights/best.pth` (epoch 72) | `8efcbb3b2e87876c0c384223df8cedc81bdf545d4280d1259d1c3aa78d9ab9ff` |

Licence: Ultralytics YOLO weights are AGPL-3.0; RTMDet / MMRotate weights are Apache-2.0 (see `docs/frameworks.md`).
