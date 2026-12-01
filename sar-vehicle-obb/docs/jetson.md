# Deploying on NVIDIA Jetson (Orin Nano / NX / AGX, Thor)

Step-by-step offline commands (PC and Jetson): [offline_inference.md](offline_inference.md).

1. **Train on a workstation/GPU server** (`sarvd train`), copy `best.pt` to the Jetson - or use the released
   `weights/yolo26s_robust.pt` (Git LFS: `git lfs pull` before copying the repo; `weights/README.md`).
2. **On the Jetson**, use the Ultralytics JetPack container (matches CUDA/TensorRT):
   ```bash
   docker build -f docker/Dockerfile.jetson -t sarvd:jetson --build-arg BASE=ultralytics/ultralytics:latest-jetson-jetpack6 .
   docker run -it --rm --ipc=host --runtime=nvidia -v $PWD:/work sarvd:jetson
   ```
   (JetPack 5 → `latest-jetson-jetpack5`; Thor/JetPack 7 → the matching tag.) Without Docker, install the
   Jetson PyTorch wheel first, then `pip install -e . --no-deps && pip install shapely tifffile pyyaml tqdm`.
3. **Build the TensorRT engine on the device** (engines are not portable between GPUs/TensorRT versions):
   ```bash
   sarvd export -w best.pt --format engine --half --batch 8 --imgsz 512          # FP16
   sarvd export -w best.pt --format engine --int8 --data data/processed/sived_ms/dataset.yaml --batch 8   # INT8 (calibrated)
   ```
4. **Run tiled inference with the engine** (the last batch is padded automatically for static-batch engines):
   ```bash
   sarvd predict -w best.engine --batch 8 scene.tif --target-spacing 0.25 --out /work/out
   ```

Model sizing (512² tiles): `yolo26n-obb` for Orin Nano, `yolo26s-obb` for Orin NX, `s`/`m` for AGX Orin/Thor.
A 10k × 10k scene at 0.25 m with 50 % overlap is ~1,500 tiles. Use `--overlap 0.25` for ~2× speed if vehicles
are ≪ tile size. Memory: the scene is held as uint8 after normalisation; float32/complex inputs need ~4–8 B/px
during conversion — pre-convert huge SICDs with `sarvd convert` on a workstation if RAM is tight.
Custom FM backbones: check the FM exports to ONNX first (`--format onnx`) — unsupported ops are the usual blocker.

## Other engines on Jetson
* **native** (own code): `sarvd export -w best.pt --engine native --format onnx` (dynamic batch). Either run it
  with onnxruntime-gpu for Jetson (TensorRT execution provider is picked automatically):
  `sarvd predict -w best.onnx scene.tif ...`, or build a plain engine with
  `trtexec --onnx=best.onnx --fp16 --minShapes=images:1x1x512x512 --optShapes=images:8x1x512x512 --maxShapes=images:16x1x512x512 --saveEngine=best.trt`
  (decoding is a 3x3 max-pool + top-k, no NMS plugin needed).
* **mmrotate** (Apache-2.0): build mmcv on the device (`FORCE_CUDA=1 scripts/build_mmcv.sh`) and convert with
  MMDeploy `tools/deploy.py configs/mmrotate/rotated-detection_tensorrt-fp16_static-512x512.py best.py best.pth`.
* **cfar**: CPU only, no export needed.
