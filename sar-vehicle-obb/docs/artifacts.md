# SAR artifacts: simulation and robustness study

`src/sarvd/artifacts.py` synthesises artifacts in the **complex** domain. For detected uint8 imagery (SIVED)
the image is mapped back to linear amplitude through an assumed log display (`display_db_range`, default
50 dB) and given random phase (fully developed speckle). Untouched pixels round-trip exactly.

| Effect | Physics | Parameters (configs/artifacts.yaml) | Label handling |
|---|---|---|---|
| `moving_targets` | Radial velocity v_r → azimuth shift Δx = R·v_r/V ("train off the track"); along-track velocity v_a → azimuth defocus ≈ 2·v_a·T_ap | `fraction`, `shift_px`, `defocus_px`, `label_mode` | `apparent` (default): box follows the displaced signature, flagged *difficult* if smear > length; `true`: keep the true position; `difficult`: ignore |
| `strong_scatterers` | Bright point targets with band-limited windowed PSF: `rect` → -13.3 dB PSLR '+' sidelobes; `hamming` ≈ -43 dB; `taylor` (n̄=4, -35 dB) | `n`, `sir_db` (re. median clutter), `window`, `bandwidth`, `placement` (near_targets/random/brightest) | unchanged |
| `reweight` | True complex only: change the spectral weighting (e.g. taylor → rect) to raise every sidelobe | `from_window`, `to_window` | unchanged |
| `rfi` | Narrowband: bright streaks along range at fixed azimuth (tilt for chirped emitters); broadband: noise bursts over azimuth blocks | `kind`, `n_streaks`, `inr_db`, `width_px`, `tilt_deg`, `n_bursts`, `burst_frac` | unchanged |
| `azimuth_ambiguity` | Ghost scene copies at ±PRF ambiguity offset, AASR dB | `offset_px`, `aasr_db` | ghosts are **not** labelled → they count as false alarms |
| `thermal_noise` | Additive complex Gaussian noise (NESZ change) | `cnr_db` | unchanged |
| `self_sidelobes` | Detected-data analogue of `reweight`: every scatterer ≥ `thr_db` above its **local** clutter (vehicles included) gets the sidelobe part of a windowed-sinc response at a chosen PSLR (coherent, random phase) - as if processed with weaker / no weighting | `pslr_db`, `oversample` (px per resolution cell), `thr_db`, `axes` (both/range/azimuth) | unchanged |
| `resample_alias` | Decimation without anti-alias filter, interpolated back (jagged edges, speckle moiré) | `factor`, `up` (nearest/linear) | unchanged |

Rules of thumb for picking parameters:
* Spaceborne (R ≈ 600 km, V ≈ 7.5 km/s): 1 m/s radial → ~80 m shift. Airborne (R ≈ 10 km, V ≈ 100 m/s): 1 m/s → ~100 m.
  Real movers often leave the scene/road entirely; `shift_px` 20–80 px models slow movers at 0.1–0.3 m spacing.
  Use `sarvd.artifacts.azimuth_shift_m()` and `defocus_px_from_along_track()` to convert.
* `azimuth_axis: 1` = azimuth along image columns (sarpy SICD convention). Set 0 if your images are transposed.

## Commands
```bash
sarvd artifacts img.jpg --labels img.txt --scenarios clean moving_heavy sidelobes_rect rfi_narrow ambiguity
sarvd robustness -w best.pt --target-spacing 0.25                       # all scenarios, full test set
sarvd robustness -w best.pt --target-spacing 0.25 --scenarios clean moving_light moving_heavy --limit 30
```
Writes `runs/robustness/robustness_summary.{md,csv}` (mAP50, P, R, F1, FP/image, ΔmAP vs clean) plus
per-scenario `metrics.json` and visualisations (green = detections ≥ conf, red = ground truth).

## Using artifacts for training
* Offline: `augment_artifacts.prob: 0.25` in the config corrupts 25 % of training image-scales with a random
  scenario during `sarvd prepare` (difficult/heavily smeared movers are dropped from labels).
* Online (`sar_aug`, a new draw every epoch, all three engines): besides the radiometric ops (`docs/training.md`)
  there are three artifact ops, off by default:

  | op | what | default range |
  |---|---|---|
  | `sidelobes` | own-scatterer sidelobes (`self_sidelobes` above) | PSLR -22..-11 dB, 1.2-2.5 px/cell, sources ≥ 18-28 dB above local clutter, axes both/range/azimuth |
  | `ambiguity` | ghost copies along a random axis, added in intensity | -22..-12 dB, offset 10-40 % of the tile |
  | `alias` | decimation x1.5-3 without anti-alias filter, back with nearest/linear | |

* **Expecting stronger sidelobes / more aliasing in new data:** `configs/colab_scene_robust.yaml`
  (`notebooks/colab_sarvd_scene_robust.ipynb`) switches both on (offline 30 %: `sidelobes_self`,
  `sidelobes_self_heavy`, `sidelobes_rect`, `aliasing`, `ambiguity`, movers, RFI, noise; online: `sidelobes` 0.3,
  `ambiguity` 0.15, `alias` 0.15) and trains next to the baseline; `configs/bench_colab_scene_robust.yaml`
  benchmarks baseline and robust models on the same test set including the new scenarios. Keep the robust model
  only if `clean` mAP does not drop noticeably while the sidelobe / aliasing scenarios improve.
* Why it is physical: a correctly focused impulse response cannot have sidelobes above ~-13 dB (no weighting);
  only phase errors push them higher, so the ranges stop there. Only scatterers far above their local clutter
  have visible sidelobes - plain speckle peaks do not - hence the local threshold.

Compare `sarvd robustness` with and without artifact augmentation to quantify the benefit.

## Stress test: severity sweeps and the "future sensor"
`configs/bench_colab_stress.yaml` runs every scene-split model over a fine spacing grid (0.1-0.5 m, including
0.2 / 0.3 m that are never trained on) and over fixed-severity scenarios: `sl_pslr_m20/m16/m13/m10` (own-scatterer
sidelobes at -20...-10 dB PSLR), `alias_x1_5/x2/x3`, `amb_m16/m12/m8` (ghosts), plus `future_sensor` (stronger
sidelobes + aliasing + ghosts + lower SNR at once) and `future_sensor_heavy` (worst case). `sidelobes_taylor` is the
control (normal weighting, should equal `clean`). First result (scene split, AP50 at 0.25 m, baseline -> robust):
YOLO26s 0.69 -> 0.88 at -13 dB sidelobes, 0.50 -> 0.79 with -8 dB ghosts, 0.52 -> 0.83 on `future_sensor` and
0.31 -> 0.76 on `future_sensor_heavy`, for -0.017 on clean images - the other engines behave the same.
`moving_true_pos` is ~0 for every model by construction (the vehicle is displaced 20-80 px from its labelled
true position).
