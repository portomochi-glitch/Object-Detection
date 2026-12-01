"""QGIS label conversion: GeoTIFF (reprojected .shp), SLC with GCPs (GeoJSON) and non-georeferenced (QGIS y<0)."""
import json
import math

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
shapefile = pytest.importorskip("shapefile")

from rasterio.control import GroundControlPoint  # noqa: E402
from rasterio.crs import CRS  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from rasterio.warp import transform as warp  # noqa: E402

from sarvd.gis_labels import convert  # noqa: E402
from sarvd.labels import read_dota  # noqa: E402

UTM = CRS.from_epsg(32648)
X0, Y0, GSD = 360000.0, 150000.0, 0.25          # Singapore-ish UTM 48N, 0.25 m pixels


def _rect(cx, cy, L, W, deg):
    t = math.radians(deg)
    u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    return np.array([[cx, cy] + sx * L / 2 * u + sy * W / 2 * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _pix_to_utm(c, r):
    return X0 + c * GSD, Y0 - r * GSD


def test_geotiff_with_reprojected_shapefile(tmp_path):
    img = tmp_path / "scene_a.tif"
    with rasterio.open(img, "w", driver="GTiff", width=400, height=300, count=1, dtype="float32", crs=UTM,
                       transform=Affine(GSD, 0, X0, 0, -GSD, Y0)) as ds:
        ds.write(np.random.rand(1, 300, 400).astype("float32"))
    # vehicle 4.8 x 2.0 m at pixel (200, 100), 30 deg, drawn in WGS84; one outside the image; one point
    car = _rect(*_pix_to_utm(200, 100), 4.8, 2.0, 30)
    far = _rect(*_pix_to_utm(900, 100), 4.8, 2.0, 0)
    w = shapefile.Writer(str(tmp_path / "labels"), shapeType=shapefile.POLYGON)
    w.field("type", "C")
    for poly, cls in ((car, "car"), (far, "car")):
        lon, lat = warp(UTM, CRS.from_epsg(4326), poly[:, 0].tolist(), poly[:, 1].tolist())
        ring = list(zip(lon, lat))[::-1]                    # clockwise outer ring
        w.poly([ring + ring[:1]])
        w.record(cls)
    w.close()
    w = shapefile.Writer(str(tmp_path / "points"), shapeType=shapefile.POINT)
    w.field("type", "C")
    lon, lat = warp(UTM, CRS.from_epsg(4326), [X0 + 10], [Y0 - 10])
    w.point(lon[0], lat[0])
    w.record("car")
    w.close()
    (tmp_path / "labels.prj").write_text(CRS.from_epsg(4326).to_wkt())
    (tmp_path / "points.prj").write_text(CRS.from_epsg(4326).to_wkt())

    rows = convert([img], [tmp_path / "labels.shp", tmp_path / "points.shp"], tmp_path / "out", class_field="type")
    r = rows[0]
    assert (r["georef"], r["kept"], r["outside"], r["points"]) == ("affine", 1, 1, 1)
    assert abs(r["median_len_m"] - 4.8) < 0.05 and abs(r["median_wid_m"] - 2.0) < 0.05
    objs, _ = read_dota(tmp_path / "out" / "labels" / "scene_a.txt")
    assert objs.names == ["car"]
    assert np.allclose(objs.polys[0].mean(0), [200, 100], atol=0.2)
    assert (tmp_path / "out" / "previews" / "scene_a.png").exists()


def test_slc_with_gcps_and_geojson(tmp_path):
    img = tmp_path / "slc_b.tif"
    gcps = [GroundControlPoint(row=r, col=c, x=_pix_to_utm(c, r)[0], y=_pix_to_utm(c, r)[1])
            for r in (0, 150, 299) for c in (0, 200, 399)]
    with rasterio.open(img, "w", driver="GTiff", width=400, height=300, count=1, dtype="complex64") as ds:
        ds.write((np.random.rand(1, 300, 400) + 1j * np.random.rand(1, 300, 400)).astype("complex64"))
        ds.gcps = (gcps, UTM)
    car = _rect(*_pix_to_utm(120, 220), 5.0, 2.2, -45)
    gj = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32648"}},
          "features": [{"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [car.tolist() + [car[0].tolist()]]}}]}
    (tmp_path / "slc_b.geojson").write_text(json.dumps(gj))
    r = convert([img], [tmp_path / "slc_b.geojson"], tmp_path / "out", pixel_spacing="0.25")[0]
    assert (r["georef"], r["kept"]) == ("gcp", 1)
    objs, _ = read_dota(tmp_path / "out" / "labels" / "slc_b.txt")
    assert objs.names == ["vehicle"] and np.allclose(objs.polys[0].mean(0), [120, 220], atol=0.5)
    assert abs(r["median_len_m"] - 5.0) < 0.1


def test_non_georeferenced_qgis_pixel_coordinates(tmp_path):
    img = tmp_path / "raw_c.tif"
    with rasterio.open(img, "w", driver="GTiff", width=200, height=100, count=1, dtype="uint8") as ds:
        ds.write(np.zeros((1, 100, 200), "uint8"))
    box = _rect(50, 40, 20, 8, 10)
    qgis = np.stack([box[:, 0], -box[:, 1]], 1)        # QGIS shows un-georeferenced rasters with y = -row
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [qgis.tolist() + [qgis[0].tolist()]]}}]}
    (tmp_path / "raw_c.geojson").write_text(json.dumps(gj))
    other = tmp_path / "other.tif"
    with rasterio.open(other, "w", driver="GTiff", width=10, height=10, count=1, dtype="uint8") as ds:
        ds.write(np.zeros((1, 10, 10), "uint8"))
    rows = convert([img, other], [tmp_path / "raw_c.geojson", tmp_path / "unused.geojson"], tmp_path / "out", previews=False) \
        if False else convert([img, other], [tmp_path / "raw_c.geojson"], tmp_path / "out", previews=False)
    assert (rows[0]["georef"], rows[0]["kept"]) == ("pixel", 1)
    objs, _ = read_dota(tmp_path / "out" / "labels" / "raw_c.txt")
    assert np.allclose(objs.polys[0].mean(0), [50, 40], atol=0.1)
