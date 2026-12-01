"""QGIS / GIS vehicle labels (.shp, .geojson) -> DOTA labels in image pixel coordinates.

    python scripts/gis_to_dota.py --images D:/sar/tiff --labels D:/sar/labels.shp --out D:/sar/dota
See src/sarvd/gis_labels.py (or --help) for how GeoTIFF, SLC (GCP / RPC) and non-georeferenced images are handled.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sarvd.gis_labels import main  # noqa: E402

if __name__ == "__main__":
    main()
