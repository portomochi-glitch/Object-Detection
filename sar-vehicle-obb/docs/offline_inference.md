# Offline inference: Windows PC and Jetson

Detect vehicles in new SAR scenes on a machine **without internet**. Recommended model: the robust YOLO26s
(`sarvd_runs/scene_robust/obb/yolo26s/weights/best.pt` on Google Drive), best under sidelobes, aliasing and
ghosts (see the slides / `docs/artifacts.md`). It ships in the repo as `weights/yolo26s_robust.pt` via Git LFS:
run `git lfs pull` on a PC with internet before copying the repo (`weights/README.md`).

Two steps on every machine: **harmonise** the new data to the training look (once per sensor), then **predict**.

## Windows PC (PowerShell, NVIDIA GPU or CPU)

### Once, on a PC with internet: collect the wheels
Use the same Python version as the offline PC (here 3.11):
```powershell
cd "D:\My Drive\Work\Object Detection\sar-vehicle-obb"
py -3.11 -m pip download -d offline\wheels torch torchvision --index-url https://download.pytorch.org/whl/cu124
py -3.11 -m pip download -d offline\wheels ".[all]"
```
CPU-only PC: use `--index-url https://download.pytorch.org/whl/cpu` instead. Fetch the trained models, then
copy the repo folder (with `offline\wheels` and `weights\`) to the offline PC:
```powershell
git lfs install; git lfs pull     # weights\*.pt must be ~20 MB, not ~130-byte LFS pointer files
dir weights
```

### On the offline PC: install
```powershell
cd C:\sar-vehicle-obb
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install --no-index --find-links offline\wheels torch torchvision
pip install --no-index --find-links offline\wheels -e ".[all]"
$env:SARVD_OFFLINE = "1"          # no update checks / downloads (set it in every new shell)
python -m pytest -q               # optional self-check
```

### Harmonise, then detect
```powershell
# 1. harmonise a representative batch (>= 10 scenes) of the new sensor; prints the chosen detector spacing
python scripts\harmonize_sar.py harmonize D:\sar\new_scenes --out D:\sar\new_scenes_h --ref-sensor FARAD
#    complex SICD / NITF: add --ground (slant -> ground range); later single scenes reuse the fit:
python scripts\harmonize_sar.py harmonize D:\sar\scene_042.ntf --out D:\sar\scene_042_h --ground `
    --params-from D:\sar\new_scenes_h\harmonize_report.json

# 2. detect (GPU: --device 0, no GPU: --device cpu)
sarvd predict -w weights\yolo26s_robust.pt D:\sar\new_scenes_h\images --target-spacing 0.25 --device 0 --out runs\predict_new
```
Use `--target-spacing 0.25` (0.15-0.25 m is the most accurate range; the models are weak at 0.5 m). Outputs per
scene in `runs\predict_new`: `<scene>.txt` (DOTA polygons + score), `<scene>.geojson` and `<scene>_det.png`.
Check `harmonize_report.png` and the `_det.png` images before trusting the numbers (`docs/new_data.md`).

For 8-bit display images (PNG / JPG) harmonisation only re-fits the contrast; on MiniSAR that did not help and its
texture-based spacing pick (0.5 m) was the worst - keep `--target-spacing 0.25` whatever it prints. For a sensor
the model has never seen, the reliable fix is **~20 labelled images**: fine-tuning the robust model on them for
30 epochs (`configs/colab_loso_minisar_fewshot.yaml`, ~20 min on a Colab L4) raised MiniSAR AP50 from 0.67 to 0.86.
That MiniSAR model ships as `weights\yolo26s_minisar_k20.pt`: use it in place of `yolo26s_robust.pt` for MiniSAR data.

## Jetson (JetPack 6, Docker)

### Once, while the Jetson (or another JetPack 6 Jetson) is online
```bash
cd ~/sar-vehicle-obb                      # repo copy with weights/yolo26s_robust.pt
docker build -f docker/Dockerfile.jetson -t sarvd:jetson .
# build the TensorRT engine now: Ultralytics may install onnx/onnxslim during export
docker run --rm --ipc=host --runtime=nvidia -v $PWD:/work sarvd:jetson \
    export -w weights/yolo26s_robust.pt --format engine --half --batch 8 --imgsz 512
docker save sarvd:jetson | gzip > sarvd_jetson.tar.gz   # for other, offline Jetsons of the same JetPack
```
Engines only run on the GPU / TensorRT version they were built on: build one per Jetson model and JetPack.
Orin Nano: train and export `yolo26n-obb` instead (`docs/jetson.md`).

### On the offline Jetson
```bash
gunzip -c sarvd_jetson.tar.gz | docker load          # only if the image was built elsewhere
cd ~/sar-vehicle-obb
R="docker run --rm --ipc=host --runtime=nvidia -e SARVD_OFFLINE=1 -v $PWD:/work"
# 1. harmonise (uint8 / float / complex TIFF; SICD needs sarpy - or harmonise on the PC and copy *_h/images)
$R --entrypoint python sarvd:jetson scripts/harmonize_sar.py harmonize /work/scenes --out /work/scenes_h --ref-sensor FARAD
# 2. detect with the engine
$R sarvd:jetson predict -w weights/yolo26s_robust.engine --batch 8 /work/scenes_h/images --target-spacing 0.25 --out /work/out
```
`--overlap 0.25` roughly doubles the speed when vehicles are much smaller than a 512 px tile. Without Docker:
install the JetPack PyTorch wheel, then `pip install -e . --no-deps && pip install shapely tifffile pyyaml tqdm scipy`
and run the same `sarvd` / `python scripts/harmonize_sar.py` commands directly.
