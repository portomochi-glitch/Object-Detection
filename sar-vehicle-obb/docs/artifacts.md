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
* Online radiometric aug (`sar_aug`) is separate — see `docs/training.md`.
Compare `sarvd robustness` with and without artifact augmentation to quantify the benefit.
