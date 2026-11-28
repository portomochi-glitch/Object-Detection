# Complex SAR → TIFF

## Built-in: `sarvd convert`
```bash
# SICD / NITF (Umbra, Capella), Capella SLC tif+json, ICEYE SLC h5, Sentinel-1 SLC, RCM, RS2, TSX, CSK ... via sarpy
sarvd convert scene_SICD.ntf scene_db.tif --remap db                # 8-bit dB, spacing from SICD Grid.Row/Col.SS
sarvd convert scene_SICD.ntf scene_g.tif --remap db --ground       # 1st-order ground-range spacing (SS / cos graze)
sarvd convert scene_SICD.ntf scene_ml.tif --looks 2 2               # 2x2 multilook (less speckle, spacing x2)
sarvd convert slc_iq.tif out.tif --pixel-spacing 0.25,0.3           # complex GeoTIFF (CInt16/CFloat32) or 2-band I/Q
sarvd convert chip.npy out.tif --remap sarpy:nrl                    # any sarpy remap (nrl, pedf, density, ...)
sarvd convert scene_SICD.ntf amp.tif --remap amplitude              # float32 |x|, let sarvd normalise later
```
Remaps: `db` (default; same family as the detector's normalisation), `density`, `nrl`, `sqrt`, `linear`,
`amplitude`, `intensity`, `sarpy:<name>`. Pixel spacing is written into the TIFF description **and** a sidecar
`.json`, so `sarvd predict scene_db.tif` picks it up without `--pixel-spacing`.

Keep training and test radiometry consistent: SIVED chips are 8-bit log-like JPGs. `db` with a 1–99.8 %
stretch is a good match; `sar_aug` (gain/contrast/gamma/JPEG jitter) makes the detector tolerant to the rest.

## Ready-made tools
| Tool | What it does | Notes |
|---|---|---|
| **sarpy** (NGA, MIT) `pip install sarpy` | Read/write SICD, SIDD, CPHD; read most commercial SLCs and convert to SICD; remaps (`sarpy.visualization.remap`: density, brighter, darker, high-contrast, linear, log, NRL, PEDF); ortho-rectification (`sarpy.processing.ortho_rectify`) | Used by `sarvd convert`. Best general choice |
| **umbra-py** `pip install "umbra-py[convert]"` | Search/download Umbra open data; SICD → geocoded COG; ML chips | Amplitude only (phase dropped) |
| **GDAL** | `gdal_translate DERIVED_SUBDATASET:AMPLITUDE:slc.tif amp.tif` (also INTENSITY, LOGAMPLITUDE, PHASE); NITF/SICD reading via the NITF driver | No SAR-specific remaps; great for batch amplitude/dB |
| **ESA SNAP** (`gpt`) | Sentinel-1/ICEYE/TSX/CSK calibration, multilook, terrain correction | Heavy; best for calibrated σ⁰ products |
| **osml-imagery-toolkit** (AWS) | SICD/SIDD I/O, remaps (quarter-power default), tiling | Good for large NITF pipelines |
| **ISCE2/3, sarsen** | InSAR / geocoding | Not needed for detection |

Pitfalls
* SICD arrays are **rows = range, cols = azimuth** in the *slant* plane; spacing is slant-plane unless
  `Grid.ImagePlane == GROUND`. Ground-range spacing ≈ slant spacing / cos(grazing).
* Vendor GEC/GEO products are already geocoded (north-up, square pixels) — use their geotransform spacing directly.
* Pixel spacing ≠ resolution (spacing is usually 0.6–0.8 × resolution). The detector cares about spacing.
