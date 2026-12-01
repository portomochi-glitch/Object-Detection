# Released model weights (Git LFS)

The files in this folder are stored with **Git LFS**. After `git clone`, fetch them with:
```bash
git lfs install      # once per machine
git lfs pull         # downloads weights/*.pt and weights/*.onnx
```
For an offline Windows PC, `scripts\offline_pack.ps1` does this (plus all Python wheels); see `docs/offline_inference.md`.
TensorRT `.engine` files are not stored here: build them on each Jetson (`docs/offline_inference.md`).

| file | model | trained with | use it for |
|---|---|---|---|
| `yolo26s_robust.pt` | YOLO26s-OBB | scene split + sidelobe / aliasing / ambiguity augmentation (`configs/colab_scene_robust.yaml`) | **default** detector for new SAR scenes |
| `yolo26s_robust.onnx` | same, ONNX export | - | ONNX Runtime / TensorRT conversion |
| `yolo26s_minisar_k20.pt` | YOLO26s-OBB | robust model fine-tuned on 20 labelled MiniSAR images, 30 epochs (`configs/colab_loso_minisar_fewshot.yaml`) | MiniSAR-like data (AP50 0.67 -> 0.86 on MiniSAR) |

Predict with `--target-spacing 0.25`, e.g.
`sarvd predict -w weights/yolo26s_robust.pt <images> --target-spacing 0.25 --device 0 --out runs/predict_new`.

Source runs (Google Drive, `sarvd_runs/`) and SHA-256:

| file | source | sha256 |
|---|---|---|
| `yolo26s_robust.pt` | `scene_robust/obb/yolo26s/weights/best.pt` | `11e7f5acf86af5fc761c5a59dd913198bad3e223ddd28a8f733ea33919ee6f28` |
| `yolo26s_robust.onnx` | `scene_robust/obb/yolo26s/weights/best.onnx` | `4069ecc9de093f87410ec28ef5b03ffda4a7d5b39936552e52734e45d9f6fc5b` |
| `yolo26s_minisar_k20.pt` | `loso_minisar_fewshot/obb/yolo26s_k20/weights/best.pt` | `5576fb02875e3642fdd07a34071f3b0061c0dc60e11f9c5ba1725124b5e9b224` |

Licence: Ultralytics YOLO weights are AGPL-3.0 (see `docs/frameworks.md`).
