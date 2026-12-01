# Your own SAR data: make it look like the training data

A detector trained on SIVED has learnt three things besides "what a vehicle looks like":

1. **size in pixels** - a 4.5 m car is 18 px at 0.25 m/px; it was trained at 0.1-0.5 m/px;
2. **texture** - how many pixels one resolution cell spans, how strong the speckle is, how bright scatterers spread
   (sidelobes);
3. **contrast** - how SAR amplitude was mapped to the uint8 grey levels it sees.

New data differs in all three. `scripts/harmonize_sar.py` (code and full explanation: `src/sarvd/harmonize.py`)
measures SIVED, measures your data, converts your data and reports how close the result is, **without labels**.

```bash
python scripts/harmonize_sar.py reference data/raw/SIVED          # once -> configs/harmonize/sived_reference.json
python scripts/harmonize_sar.py selftest  data/raw/SIVED          # proves the procedure (known answer)
python scripts/harmonize_sar.py harmonize my_scenes/ --out my_scenes_h --ground --sived data/raw/SIVED
sarvd predict -w weights/yolo26s_robust.pt my_scenes_h/images --target-spacing <spacing printed by harmonize>
```
`configs/harmonize/sived_reference.json` is committed, so `reference` is only needed if you change SIVED or the
training spacings.

## Supported inputs
Complex data is the main case - only complex data gets the sidelobe treatment (step 2 below).

| your data | read with | harmonize does |
|---|---|---|
| SICD / NITF / any sarpy-readable complex product (Capella, ICEYE, Sentinel-1 SLC, ...) | sarpy (`pip install -e ".[complex]"`); spacing + geometry from metadata | apodize if weakly / un-weighted → \|s\| → contrast fit → target spacing → report. Use `--ground` (SICD spacing is usually slant range) |
| complex GeoTIFF: 1 complex band (CInt16 / CFloat32) or 2 bands I, Q | rasterio / tifffile | same as SICD |
| complex `.npy` | numpy | same |
| detected float / uint16 amplitude (or intensity) TIFF | rasterio / tifffile | everything except apodization (without phase, sidelobes cannot be removed) |
| TIFF already in dB | rasterio / tifffile | same - pass `--kind db`, otherwise the dB values are treated as amplitude and logged again |
| uint8 TIFF / PNG / JPG (already stretched) | image | contrast re-fitted on the existing grey levels (`--kind display`) |

Intensity instead of amplitude is fine (the fit is relative to the data spread, the factor 2 in dB cancels).

Pixel spacing comes from the metadata, a sidecar `<file>.json` (`pixel_spacing_row`, `pixel_spacing_col`) or
`--pixel-spacing ROW[,COL]`. Watch out for:
* **non-georeferenced complex TIFFs** usually carry no spacing → sidecar or `--pixel-spacing`;
* **2-band TIFFs are always read as I/Q** (unless a `bands` tag says otherwise) - split e.g. HH/HV amplitude pairs
  into single-band files first;
* **memory:** the whole product is loaded; a 20k x 20k complex scene needs several GB of RAM - crop very large ones;
* **status:** the complex path is tested on synthetic data (unweighted point target -13.9 → -35.6 dB PSLR,
  complex `.npy` end to end) but not yet on a real SICD; `scripts/get_umbra_sample.sh` fetches a free Umbra
  SICD to check metadata, slant-to-ground projection and weighting detection on real data first.

## What `harmonize` does, step by step

| step | what | why |
|---|---|---|
| 1 spacing | read the true ground pixel spacing; `--ground` projects SICD slant range to ground range (÷ cos graze) | vehicle size in metres must be right; slant-range spacing makes vehicles look short in range |
| 2 sidelobes (complex only) | measure the spectral weighting along range and azimuth (edge/centre power of the occupied band: ~1 unweighted, ~0.2 Taylor, ~0.07 Hamming); if flatter than Taylor, divide the measured profile out and apply a Taylor (n̄=4, -35 dB) window | unweighted processing gives -13 dB '+' sidelobes around every vehicle; weighting removes them **before** detection, which beats any augmentation. `--apodize none` to keep them, `always` to force |
| 3 detect + dB | \|s\| → 20·log10 | SAR speckle is multiplicative; in dB it is additive with a constant spread, so one contrast window suits every scene |
| 4 contrast | **anchored dB window** `u8 = 255·clip((dB − anchor + a)/(a + b), 0, 1)^γ`; anchor = median dB per file (`--anchor image`, default) or over all files (`dataset`); (a, b, γ) fitted so the uint8 quantiles **at the detector spacing** match SIVED | see "Contrast" below |
| 5 detector spacing | for every training spacing that needs ≤ 2× upsampling, compare speckle std and autocorrelation width with SIVED at that spacing; pick the best (or `--target-spacing`) | the detector works at any trained spacing; choosing the one where your texture matches SIVED's closes the resolution/oversampling gap the spacing alone does not show |
| 6 write | `images/<stem>.png` (uint8, native grid) + `images/<stem>.png.json` (true spacing, chosen detector spacing, parameters), previews at the detector spacing, `harmonize_report.{json,png}` | `sarvd predict/eval` then resample exactly like the training data (uint8, INTER_AREA) |

## Contrast: which stretch for complex / unseen data?

Use the **anchored dB (log) window** - what the script fits. Reasons:

* **log, not linear / sqrt:** amplitude spans 50-70 dB; linear or square-root stretches either crush clutter to
  black or saturate every vehicle, and their result depends on the brightest pixel in the scene;
* **fixed width (a + b dB), not per-image percentiles:** a percentile stretch moves with scene content - a few
  corner reflectors, a lake or a big car park change the window and with it the vehicles' grey level. A fixed dB
  width keeps radar cross-section ratios (vehicle vs clutter) the same in every scene;
* **anchored at the median:** removes the unknown calibration / gain of a new sensor; SIVED chips have a nearly
  constant clipped fraction (~1.7 % black, 1-2 % white) but very different median brightness, i.e. SIVED was
  stretched once per scene - per-file anchoring of full scenes reproduces that;
* **not histogram equalisation / CLAHE:** they destroy radiometry, amplify speckle in dark scenes and the detector
  never saw such images;
* for complex data always detect first (\|s\|), never stretch real/imaginary parts; apodize (step 2) before detecting.

The fit needs a **representative batch** (≥ 10 scenes with a SIVED-like mix of clutter, buildings and vehicles):
quantile matching assumes similar scene content. Pick the closest SIVED sub-collection with `--ref-sensor`
(FARAD / MiniSAR airborne ≈ 0.1 m, MSTAR-in-clutter ≈ 0.2 m). For later single images reuse the fit:
`--params-from my_scenes_h/harmonize_report.json` (same spacing and window, no re-fit).

## How to know you did it right

The script prints and saves (`harmonize_report.json`, `harmonize_report.png`):

| check | meaning | good | if bad |
|---|---|---|---|
| quantile MAE, histogram W1 / KS | uint8 distribution vs SIVED at the detector spacing; Q-Q plot on the diagonal | ≤ 6 grey levels | wrong `--kind` (complex/amplitude/dB/display), nodata not zero, unrepresentative batch → `--ref-sensor`, more scenes |
| speckle std ratio | strength of speckle in homogeneous clutter | 0.8-1.25 | fewer looks than SIVED → coarser detector spacing; or wrong spacing metadata |
| ACF width ratio | pixels per resolution cell (oversampling / smoothing) | 0.8-1.25 | > 1 smoother → coarser spacing; < 1 sharper / aliased → check spacing metadata |
| vehicle length (`--labels` or `--weights`) | median vehicle length in metres vs SIVED: **5.3 m** for FARAD / MiniSAR (cars), **7.7 m** for MSTAR (tanks, APCs), 6.2 m for `all`. Use `--ref-sensor FARAD` for car scenes | 0.85-1.18 | the pixel spacing is wrong (slant vs ground!) - fix this first, everything else depends on it; with `--weights` also check the boxes (see below) |

Then, in this order:
1. **Look**: the report shows your previews next to SIVED tiles at the same spacing (`--sived`). Vehicles should be
   about the same size and brightness, clutter equally grainy.
2. **Label-free size check**: `--weights best.pt` measures confident detections in metres. A median far from
   SIVED's (5.3 m cars, 7.7 m military vehicles) means either wrong spacing or detector boxes that are not single
   vehicles (one box over several parked cars, trucks / buses, structures). Check the spacing metadata first;
   if it is right, look at the boxes (`sarvd predict ... --out`, `<stem>_det.png`) before trusting the number.
   Example: on an Umbra spotlight SICD of a Las Vegas stadium area the spacing, sidelobe detection (UNIFORM
   weighting found and Taylor applied), contrast and texture all checked out, but confident detections had a
   median of 9.3 m - since the spacing is right, most likely the detector's boxes on this scene type (not yet
   confirmed by looking at them).
3. **With a few labels** (even 20-50 vehicles, in DOTA format): `--labels` for the size check, then
   `sarvd eval` at the chosen spacing and one step finer / coarser. The chosen spacing should be at or near the
   best. Tune on these labelled images only and evaluate on others - never tune and report on the same images.
4. **Robustness**: `sarvd robustness -w best.pt --scenarios clean sidelobes_self aliasing ambiguity ...` shows how much
   the remaining sidelobes / aliasing cost; if a lot, train with `configs/colab_scene_robust.yaml`
   (see `docs/artifacts.md`).

`selftest` proves the machinery on data with a known answer: SIVED test images are turned into a fake sensor
(unknown dB scale and gain, complex with random phase) and harmonised back (mean error ≈ 2 grey levels,
correlation 1.00), and a point target processed without weighting is detected as such and brought from -13.9 dB
to -35.6 dB peak sidelobes, while weighted data is left alone.

## Evaluating on your own labelled data (QGIS labels, GeoTIFF and SLC)

### 1. Labels: QGIS shapefile / GeoJSON -> DOTA
Draw each vehicle as a **polygon outline** (a rotated rectangle around the vehicle; points and lines are skipped -
rotated-box evaluation needs length, width and heading). Then:
```bash
python scripts/gis_to_dota.py --images D:/sar/tiff --labels D:/sar/labels.shp --out D:/sar/tiff_dota
#   --class-field type    keep a class attribute (else every feature is 'vehicle'; eval only knows
#                         vehicle / car / tank - other names are dropped from the ground truth)
#   --labels a folder     one file per image (same stem as the image) or shared files cut per image footprint
```
It writes `labels/<stem>.txt` (DOTA, pixel coordinates of that image), `previews/<stem>.png` (boxes in red on the
image - **open a few**) and a table per image: georeferencing used, vehicles kept / outside the image / skipped, and
the median vehicle **length and width in metres** (cars ~4-5 m x 1.8-2 m). A wrong size or boxes beside the
vehicles means a wrong CRS, pairing or pixel spacing. How coordinates are mapped:

| image | mapping | note |
|---|---|---|
| GeoTIFF / geocoded product | geotransform, labels reprojected to the image CRS (.prj) | exact |
| SLC TIFF / NITF with GCPs (or RPCs) | GDAL's GCP / RPC model - the same one QGIS uses to display it | ignores terrain: fine if the labels were drawn on this SLC in QGIS; labels drawn on a *different* (geocoded) product of the scene can be off by metres - check the preview |
| no georeferencing | label coordinates are pixels; QGIS's y = -row is detected | label file needs the image's stem |

The labels stay valid for the harmonised copy: `harmonize_sar.py` keeps the native grid and the file stem.

### 2. Pixel spacing - especially for SLC
Detected GeoTIFFs in a projected CRS carry their spacing. **SLC TIFFs usually do not, and are in slant range**:
write a sidecar `<image>.tif.json` with the *ground* spacing, e.g.
`{"pixel_spacing_row": 0.62, "pixel_spacing_col": 0.48}`, where the range axis is
`slant range spacing / sin(incidence angle)` (= / cos(grazing angle)) and azimuth is unchanged. Which axis (row or
column) is range depends on the product - see its metadata. SICD / NITF read by sarpy: use `--ground` instead.
The converter's length check (step 1, `--pixel-spacing row,col` if no sidecar) confirms the spacing.
Products coarser than ~1 m cannot be brought to the 0.1-0.5 m training spacings (max 2x upsampling).

### 3. Evaluate raw and harmonised, compare
```bash
W=weights/yolo26s_robust.pt
# GeoTIFF (detected amplitude / dB / uint8)
sarvd eval -w $W --images D:/sar/tiff --labels D:/sar/tiff_dota/labels --target-spacing 0.15 0.25 0.35 --out runs/eval_tiff_raw
python scripts/harmonize_sar.py harmonize D:/sar/tiff --out D:/sar/tiff_h --ref-sensor FARAD     # --kind db if in dB
sarvd eval -w $W --images D:/sar/tiff_h/images --labels D:/sar/tiff_dota/labels --target-spacing 0.15 0.25 0.35 --out runs/eval_tiff_harm
# SLC: harmonise (apodises unweighted data, removes sidelobes) - evaluating raw complex data is not recommended
python scripts/gis_to_dota.py --images D:/sar/slc --labels D:/sar/slc_labels --out D:/sar/slc_dota
python scripts/harmonize_sar.py harmonize D:/sar/slc --out D:/sar/slc_h --ref-sensor FARAD
sarvd eval -w $W --images D:/sar/slc_h/images --labels D:/sar/slc_dota/labels --target-spacing 0.15 0.25 0.35 --out runs/eval_slc_harm
```
Each run writes `eval_summary.md/.csv` (mAP50, P, R, F1, best F1 per target spacing), and per spacing
`metrics.json`, `dets/*.txt` and `vis_*.png` (detections green, labels red). Compare the summaries; repeat with
`-w weights/yolo26s_minisar_k20.pt`. Pick spacing / model on part of the images and report on the rest.
