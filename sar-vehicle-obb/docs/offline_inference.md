# Offline use: Windows PC and Jetson

Detect vehicles in new SAR scenes on a machine **without internet**. Recommended model: the robust YOLO26s
(`sarvd_runs/scene_robust/obb/yolo26s/weights/best.pt` on Google Drive), best under sidelobes, aliasing and
ghosts (see the slides / `docs/artifacts.md`). It ships in the repo as `weights/yolo26s_robust.pt` via Git LFS:
run `git lfs pull` on a PC with internet before copying the repo (`weights/README.md`).

Two steps on every machine: **harmonise** the new data to the training look (once per sensor), then **predict**
(or **evaluate**, with labels converted by `scripts/gis_to_dota.py` - `docs/new_data.md`).

## Windows PC (PowerShell, NVIDIA GPU or CPU)

### Once, on a PC with internet: pack
Use the Python version that is installed on the offline PC (here 3.11; it must be installed on this PC too):
```powershell
cd "D:\My Drive\Work\Object Detection\sar-vehicle-obb"
powershell -ExecutionPolicy Bypass -File scripts\offline_pack.ps1 -Python 3.11          # NVIDIA GPU (CUDA 12.4)
powershell -ExecutionPolicy Bypass -File scripts\offline_pack.ps1 -Python 3.11 -Cpu     # PC without NVIDIA GPU
```
It runs `git lfs pull` (fails if `weights\*.pt` are still ~130-byte LFS pointers), downloads every wheel -
torch, the build tools and `.[all]` - into `offline\wheels`, and pins the torch build in `offline\constraints.txt`
so the offline install cannot swap it for a CPU-only torch. Copy the whole folder (with `weights\` and
`offline\`, ~3-4 GB with CUDA) to the offline PC, e.g. `C:\sar-vehicle-obb`.

### On the offline PC: install
```powershell
cd C:\sar-vehicle-obb
powershell -ExecutionPolicy Bypass -File scripts\offline_install.ps1 -Python 3.11
```
It creates `.venv`, installs from `offline\wheels` with `--no-index`, checks the models, prints whether the GPU
is visible and runs the unit tests. Then, in every new PowerShell window:
```powershell
cd C:\sar-vehicle-obb
.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
$env:SARVD_OFFLINE = "1"          # no update checks / downloads
```
<details><summary>Same steps by hand</summary>

```powershell
# PC with internet
git lfs install; git lfs pull                                              # weights\*.pt ~21 MB each
py -3.11 -m pip download -d offline\wheels pip "setuptools>=68" wheel       # needed by pip install -e offline
py -3.11 -m pip download -d offline\wheels torch torchvision --index-url https://download.pytorch.org/whl/cu124
# write the downloaded versions to offline\constraints.txt, e.g. torch==2.6.0+cu124 and torchvision==0.21.0+cu124
py -3.11 -m pip download -d offline\wheels --find-links offline\wheels -c offline\constraints.txt ".[all]"
# offline PC
py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install --no-index --find-links offline\wheels -c offline\constraints.txt torch torchvision
pip install --no-index --find-links offline\wheels -c offline\constraints.txt -e ".[all]"
```
</details>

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
