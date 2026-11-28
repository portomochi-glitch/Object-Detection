#!/usr/bin/env python
"""Harmonise new SAR data to the SIVED training look (spacing, sidelobes, texture, contrast).

    python scripts/harmonize_sar.py reference data/raw/SIVED                      # once
    python scripts/harmonize_sar.py selftest  data/raw/SIVED                      # proves the procedure
    python scripts/harmonize_sar.py harmonize my_scenes/ --out my_scenes_h --ground --sived data/raw/SIVED
    sarvd predict -w best.pt my_scenes_h/images --target-spacing <chosen spacing printed above>

Everything is explained in src/sarvd/harmonize.py and docs/new_data.md.
"""
from sarvd.harmonize import main

if __name__ == "__main__":
    main()
