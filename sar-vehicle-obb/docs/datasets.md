# Open datasets for SAR land-vehicle detection

| Dataset | Labels | Vehicles | Pixel spacing | Format / access | Use here |
|---|---|---|---|---|---|
| **SIVED** (Lin et al., *Remote Sensing* 2023) | Rotated boxes (DOTA txt + VOC xml) | 12,013 in 1,044 chips (512²) | FARAD Ka/X & MiniSAR Ku 0.1 m; MSTAR X ~0.202 m/px (0.3 m res.) | `sarvd download sived` (GitHub LFS, Google Drive fallback) | **Primary** train/val/test. Built-in adapter |
| **RSAR** (Zhang et al., CVPR 2025) | Rotated boxes, 6 classes incl. **Car** and **Tank** | ~9.6k car + ~9.5k tank train instances | Mixed sources (unknown per image) | github.com/zhasion/RSAR | Extra vehicle data: keep car/tank, `format: dota`, `pixel_spacing: null` (native only) |
| **SARDet-100K** (NeurIPS 2024) | Horizontal boxes (COCO), 6 classes incl. Car, Tank | – | Mixed | github.com/zcablii/SARDet_100K | Pre-training / source of RSAR; HBB only |
| **Mix MSTAR** (Liu et al., *Remote Sensing* 2023) | Rotated boxes, 20 fine-grained vehicle classes | 5,392 in 100 scenes (~1478×1784) | ~0.3 m (MSTAR chips blended into clutter scenes) | github.com/TheGreatTreatsby/Mix-MSTAR-mmrotate | Large-scene test of tiling+merge; map all classes → `vehicle` |
| **ATRNet-STAR** (2025) | Classification + horizontal boxes, 40 vehicle types | ~194k samples | 0.12–0.15 m, X & Ku, quad-pol | see arXiv 2501.13354 | Chips for copy-paste / FM pre-training |
| **MSTAR** (AFRL / SDMS) | Class labels (chips), no boxes | 10 classes | 0.3 m res, ~0.202 m/px, **complex** | sdms.afrl.af.mil (registration) | Complex chips for artifact studies, chip-pasting |
| **Umbra Open Data** | Unlabeled | many parking lots / ports | 0.16–1 m; SICD, SIDD, GEC, CPHD | `aws s3 ls --no-sign-request s3://umbra-open-data-catalog/` (CC BY 4.0) | Real **complex** test scenes; label a small set yourself |
| **Capella Open Data** | Unlabeled | – | ~0.3–1 m; SICD, SLC, GEO, GEC | `aws s3 ls --no-sign-request s3://capella-open-data/data/` | Same as Umbra |

Notes
* Sentinel-1 / most public C-band data (5–20 m) cannot resolve cars; vehicles need ≲0.5 m pixel spacing.
* SIVED's xml stores **resolution**, not spacing. Measured vehicle lengths in its MSTAR chips (~38 px ≈ 7.6 m)
  match 0.202 m/px, so `configs/default.yaml` uses `spacing_by_source: {MSTAR: 0.202, FARAD: 0.1, MiniSAR: 0.1}`.
* SIVED chips are 512×512 so the 90 % overlap mainly matters for upsampled scales and your own large scenes;
  smaller-than-tile resampled chips are shelf-packed (no resizing) onto 512² canvases.
* Respect each dataset's licence (MSTAR has distribution limits; Umbra/Capella CC BY 4.0 require attribution).

## Adding a DOTA-layout dataset
```
data/raw/MyData/{train,val,test}/images/*.png|tif
data/raw/MyData/{train,val,test}/labelTxt/*.txt      # x1 y1 x2 y2 x3 y3 x4 y4 class difficult
```
```yaml
data:
  sources:
    - {name: sived, format: sived, path: data/raw/SIVED}
    - {name: mydata, format: dota, path: data/raw/MyData, pixel_spacing: 0.3}   # or [row, col]; null = unknown
  class_map: {Car: vehicle, Tank: vehicle, T72: vehicle}   # anything unmapped & not in classes is dropped
```
A DOTA `gsd:` header line or a sidecar `<image>.json` with `pixel_spacing_row/col` also works per image.
