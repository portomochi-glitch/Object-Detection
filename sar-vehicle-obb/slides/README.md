# Slides

`sarvd_overview.pptx` - 22-slide overview of the repository: data and the scene split, pre-processing, augmentation,
models and backbones, how data reaches each model, training setup, results (clean accuracy, robustness, spacing,
artifact severity, future sensor, unseen sensor, official split), harmonising and integrating new data, model
recommendations, caveats. Speaker notes on every slide. Tables and charts are native PowerPoint objects (editable).

**Rebuild** (fills result tables and charts from `data/`; missing results appear as amber **TBD** cells):
```bash
pip install python-pptx
python slides/build_pptx.py
```

**Filling in the TBD slides** when the remaining runs finish - copy the benchmark summary, then rebuild:

| slide | copy | to |
|---|---|---|
| Results 6 - unseen sensor (+ summary card) | `sarvd_runs/loso_minisar/bench/<timestamp>/summary.json` | `slides/data/loso_minisar_summary.json` |
| Results 7 - closing the new-sensor gap | `sarvd_runs/minisar_adapt/bench/<timestamp>/summary.json` | `slides/data/minisar_adapt_summary.json` |
| Results 8 - official SIVED split | `sarvd_runs/bench/<timestamp>/summary.json` (from `notebooks/colab_sarvd.ipynb`) | `slides/data/official_summary.json` |
| CA-CFAR row (Results 1) | a scene-split bench that includes the `cfar` engine | merge its row into `slides/data/scene_ab_summary.json` |

Data in `data/`: `scene_ab_summary.json` (`sarvd_runs/scene_robust/bench/20261129-103749`, baseline vs robust, all
engines) and `scene_stress_summary.json` (`sarvd_runs/scene_robust/stress/20261129-110043`, spacing grid and
severity sweeps).

Figures: `augmentation_examples.jpg` and `stress_scenarios.png` (SIVED test images with simulated artifacts),
`detections_yolo26s_robust_FARAD_101.png` (benchmark visualisation), `umbra_harmonize_report.png`
(`harmonize_sar.py` on an Umbra Open Data SICD, CC BY 4.0). SIVED: Lin X. et al., *Remote Sensing* 15(11):2825, 2023.

**Example pictures** (`figures/ex_*.png`, slides "Example - ...") are rendered from the detections the benchmarks
saved on Drive (green found, orange false, red missed; operating threshold 0.25). Images were chosen with `--scan`
for typical counts, not the best case:
```
python slides/make_examples.py --runs "<Drive>/sarvd_runs" --sived <SIVED root> --harm <harmonised MiniSAR dir> \
    --farad FARAD_606 --minisar MiniSAR_74 --blind MiniSAR_66 MiniSAR_83
```
