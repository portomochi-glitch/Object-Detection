"""GIS vehicle labels (QGIS .shp / .geojson) -> DOTA labels in image pixel coordinates.

Every vehicle outline (polygon) becomes the minimum-area rotated rectangle of its vertices, measured in the
pixel grid of the image that ``sarvd eval`` / ``harmonize_sar.py`` will read, so the labels work for the raw image
and for its harmonised copy (harmonize keeps the native grid and the file stem).

How map coordinates are turned into pixels, per image (first that applies):
  affine  GeoTIFF / orthorectified product with a geotransform; labels are reprojected to the image CRS first
  gcp     SLC / slant-range product with ground control points (GDAL's GCP polynomial, as QGIS displays it)
  rpc     product with RPC coefficients
  pixel   no georeferencing: label coordinates are pixel (x = column, y = row). QGIS shows such rasters with
          y = -row, which is detected automatically (``--pixel-y auto``).

Which label file belongs to which image: a label file with the image's stem wins; otherwise, for georeferenced
images, every label file given is used and only features whose centre falls inside the image are kept.
Points and lines carry no outline / orientation and are skipped (reported), because rotated-IoU evaluation
needs the vehicle outline.

    python scripts/gis_to_dota.py --images D:/sar/tiff --labels D:/sar/labels.shp --out D:/sar/dota
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

LABEL_EXTS = {".shp", ".geojson", ".json"}


# --------------------------------------------------------------------------- reading label files
@dataclass
class Feature:
    rings: list[np.ndarray]          # outer rings, each (N, 2) in label-file coordinates
    kind: str                        # polygon | point | line | empty
    props: dict = field(default_factory=dict)


def _signed_area(r: np.ndarray) -> float:
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _read_shp(path: Path) -> tuple[list[Feature], str | None]:
    try:
        import shapefile  # pyshp
    except ImportError as e:
        raise ImportError("Reading .shp needs pyshp: pip install pyshp  (or export the layer from QGIS as "
                          "GeoJSON: right-click > Export > Save Features As > GeoJSON)") from e
    feats = []
    with shapefile.Reader(str(path)) as r:
        names = [f[0] for f in r.fields[1:]]
        for sr in r.iterShapeRecords():
            sh, props = sr.shape, dict(zip(names, list(sr.record)))
            pts = np.asarray(sh.points, np.float64).reshape(-1, 2)
            st = sh.shapeType % 10 if sh.shapeType != 31 else 5
            if len(pts) == 0:
                feats.append(Feature([], "empty", props))
            elif st == 5:  # polygon: outer rings are clockwise in a shapefile, holes counter-clockwise
                parts = list(sh.parts) + [len(pts)]
                rings = [pts[a:b] for a, b in zip(parts[:-1], parts[1:]) if b - a >= 3]
                outer = [g for g in rings if _signed_area(g) <= 0] or rings
                feats.append(Feature(outer, "polygon", props))
            elif st in (1, 8):
                feats.append(Feature([pts], "point", props))
            else:
                feats.append(Feature([pts], "line", props))
    prj = path.with_suffix(".prj")
    crs = prj.read_text(errors="ignore").strip() if prj.exists() else None
    return feats, crs or None


def _read_geojson(path: Path) -> tuple[list[Feature], str | None]:
    gj = json.loads(path.read_text())
    items = gj.get("features", [gj] if gj.get("type") == "Feature" else [])
    feats = []
    for f in items:
        g, props = f.get("geometry") or {}, f.get("properties") or {}
        t, c = g.get("type", ""), g.get("coordinates")
        if t == "Polygon" and c:
            feats.append(Feature([np.asarray(c[0], np.float64)[:, :2]], "polygon", props))
        elif t == "MultiPolygon" and c:
            feats.append(Feature([np.asarray(p[0], np.float64)[:, :2] for p in c if p], "polygon", props))
        elif t in ("Point", "MultiPoint"):
            feats.append(Feature([np.asarray(c, np.float64).reshape(-1, 2)], "point", props))
        elif t:
            feats.append(Feature([], "line", props))
    crs = ((gj.get("crs") or {}).get("properties") or {}).get("name")
    return feats, crs  # None = RFC 7946 default (WGS84 lon/lat) unless the data are pixel coordinates


def read_labels(path: str | Path) -> tuple[list[Feature], str | None]:
    path = Path(path)
    if path.suffix.lower() == ".shp":
        return _read_shp(path)
    return _read_geojson(path)


# --------------------------------------------------------------------------- map -> pixel
class PixelMapper:
    """Converts label coordinates to continuous (col, row) pixel coordinates of one image."""

    def __init__(self, image: str | Path):
        self.kind, self.crs, self.tr, self.spacing = "pixel", None, None, None
        self.path = Path(image)
        try:
            import rasterio
            import rasterio.transform as T
        except ImportError as e:
            raise ImportError("Georeferenced labels need rasterio: pip install -e '.[geo]'") from e
        try:
            with rasterio.open(self.path) as ds:
                self.h, self.w = ds.height, ds.width
                gcps, gcp_crs = ds.gcps
                if ds.transform is not None and not ds.transform.is_identity:
                    self.kind, self.crs, self.tr = "affine", ds.crs, T.AffineTransformer(ds.transform)
                    from .io import _spacing_from_transform
                    self.spacing = _spacing_from_transform(ds.transform, ds.crs, (self.h, self.w))
                elif gcps:
                    self.kind, self.crs, self.tr = "gcp", gcp_crs, T.GCPTransformer(gcps)
                elif ds.rpcs:
                    from rasterio.crs import CRS
                    self.kind, self.crs, self.tr = "rpc", CRS.from_epsg(4326), T.RPCTransformer(ds.rpcs)
        except rasterio.errors.RasterioIOError:  # .npy etc: size only, pixel coordinates
            from .io import read_image
            self.h, self.w = read_image(self.path).shape
        from .io import _read_sidecar, _spacing_from_meta
        self.spacing = _spacing_from_meta(_read_sidecar(self.path)) or self.spacing

    @property
    def georeferenced(self) -> bool:
        return self.kind != "pixel"

    def to_pixel(self, xy: np.ndarray, label_crs: str | None, pixel_y: str = "auto", all_y=None) -> np.ndarray:
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if self.kind == "pixel":
            ys = all_y if all_y is not None else xy[:, 1]
            flip = pixel_y == "qgis" or (pixel_y == "auto" and np.all(ys <= 0))
            return np.stack([xy[:, 0], -xy[:, 1] if flip else xy[:, 1]], 1)
        xs, ys = xy[:, 0], xy[:, 1]
        if self.crs is not None:
            from rasterio.crs import CRS
            from rasterio.warp import transform as warp

            src = CRS.from_user_input(label_crs) if label_crs else CRS.from_epsg(4326)
            if src != self.crs:
                xs, ys = map(np.asarray, warp(src, self.crs, xs.tolist(), ys.tolist()))
        rows, cols = self.tr.rowcol(xs, ys, op=lambda v: v)
        return np.stack([np.asarray(cols, np.float64), np.asarray(rows, np.float64)], 1)


def obb(pts: np.ndarray) -> np.ndarray | None:
    """Minimum-area rotated rectangle (4, 2) of pixel points; None if degenerate."""
    pts = np.asarray(pts, np.float32)
    if len(pts) < 3 or not np.all(np.isfinite(pts)):
        return None
    rect = cv2.minAreaRect(pts)
    if min(rect[1]) < 0.5:
        return None
    return cv2.boxPoints(rect).astype(np.float64)


# --------------------------------------------------------------------------- conversion
def _class_of(props: dict, class_field: str | None, default: str) -> str:
    if class_field and props.get(class_field) not in (None, ""):
        return str(props[class_field]).strip().replace(" ", "_")
    return default


def _preview(mapper: PixelMapper, polys: list[np.ndarray], out_png: Path, max_px: int = 2000) -> None:
    import rasterio

    s = min(1.0, max_px / max(mapper.h, mapper.w))
    shape = (max(1, int(mapper.h * s)), max(1, int(mapper.w * s)))
    try:
        with rasterio.open(mapper.path) as ds:
            arr = ds.read(1, out_shape=shape)
    except Exception:  # noqa: BLE001 - complex_int16 etc: full read through sarvd
        from .io import read_image
        arr = cv2.resize(np.abs(read_image(mapper.path).data).astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA)
    from .io import to_uint8
    vis = cv2.cvtColor(to_uint8(arr), cv2.COLOR_GRAY2BGR)
    for p in polys:
        cv2.polylines(vis, [np.round(p * s).astype(np.int32)], True, (0, 0, 255), 1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), vis)


def convert(images: list[Path], label_files: list[Path], out: Path, class_field: str | None = None,
            default_class: str = "vehicle", pixel_y: str = "auto", pixel_spacing=None, previews: bool = True) -> list[dict]:
    from .io import parse_spacing

    loaded = {p: read_labels(p) for p in label_files}
    by_stem = {p.stem.lower(): p for p in label_files}
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for img in images:
        m = PixelMapper(img)
        sp = parse_spacing(pixel_spacing) or m.spacing
        own = by_stem.get(img.stem.lower())
        srcs = [own] if own else (label_files if (m.georeferenced or len(label_files) == 1) else [])
        row = dict(image=img.name, georef=m.kind, label_files=",".join(s.name for s in srcs), kept=0, outside=0,
                   points=0, lines=0, degenerate=0, median_len_m=None, median_wid_m=None)
        if not srcs:
            print(f"  ! {img.name}: not georeferenced and no label file named {img.stem}.shp/.geojson - skipped")
            rows.append(row)
            continue
        polys, names, lens, wids = [], [], [], []
        for src in srcs:
            feats, crs = loaded[src]
            all_y = np.concatenate([r[:, 1] for f in feats for r in f.rings]) if m.kind == "pixel" and feats else None
            for f in feats:
                if f.kind == "point":
                    row["points"] += 1
                    continue
                if f.kind != "polygon":
                    row["lines"] += 1
                    continue
                for ring in f.rings:
                    box = obb(m.to_pixel(ring, crs, pixel_y, all_y))
                    if box is None:
                        row["degenerate"] += 1
                        continue
                    cx, cy = box.mean(0)
                    if not (0 <= cx < m.w and 0 <= cy < m.h):
                        row["outside"] += 1
                        continue
                    polys.append(box)
                    names.append(_class_of(f.props, class_field, default_class))
                    if sp:
                        e = np.diff(np.vstack([box, box[:1]]), axis=0) * np.array([sp[1], sp[0]])
                        a, b = np.hypot(e[0, 0], e[0, 1]), np.hypot(e[1, 0], e[1, 1])
                        lens.append(max(a, b))
                        wids.append(min(a, b))
        lines = [" ".join(f"{v:.1f}" for v in p.reshape(-1)) + f" {n} 0" for p, n in zip(polys, names)]
        (out / "labels" / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        row["kept"] = len(polys)
        if lens:
            row["median_len_m"], row["median_wid_m"] = round(float(np.median(lens)), 2), round(float(np.median(wids)), 2)
        row["classes"] = {n: names.count(n) for n in sorted(set(names))}
        if previews:
            try:
                _preview(m, polys, out / "previews" / f"{img.stem}.png")
            except Exception as e:  # noqa: BLE001
                print(f"  ! {img.name}: preview failed ({e})")
        rows.append(row)
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    return rows


def main(argv=None) -> None:
    import argparse

    from .io import list_images

    ap = argparse.ArgumentParser("gis_to_dota", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="image file or folder (GeoTIFF, SLC TIFF, NITF, ...)")
    ap.add_argument("--labels", required=True, help=".shp / .geojson file, or a folder of them")
    ap.add_argument("--out", required=True, help="writes labels/<stem>.txt, previews/<stem>.png, summary.json")
    ap.add_argument("--class-field", default=None, help="attribute holding the class; default: every feature is --class")
    ap.add_argument("--class", dest="default_class", default="vehicle", help="class name written (default vehicle)")
    ap.add_argument("--pixel-y", default="auto", choices=["auto", "qgis", "image"],
                    help="non-georeferenced images: qgis = y is -row (QGIS display), image = y is row")
    ap.add_argument("--pixel-spacing", default=None, help="ground m/px 'row,col' for the size check if not in metadata")
    ap.add_argument("--no-previews", action="store_true")
    a = ap.parse_args(argv)

    lp = Path(a.labels)
    label_files = sorted(p for p in lp.iterdir() if p.suffix.lower() in LABEL_EXTS) if lp.is_dir() else [lp]
    label_files = [p for p in label_files if not p.name.endswith((".png.json", ".tif.json", ".tiff.json"))]
    images = list_images(a.images)
    if not images or not label_files:
        raise SystemExit(f"found {len(images)} images and {len(label_files)} label files - check the paths")
    rows = convert(images, label_files, Path(a.out), a.class_field, a.default_class, a.pixel_y, a.pixel_spacing,
                   not a.no_previews)
    keys = ["image", "georef", "kept", "outside", "points", "lines", "degenerate", "median_len_m", "median_wid_m"]
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")
    print(f"\nlabels -> {Path(a.out) / 'labels'}   previews -> {Path(a.out) / 'previews'}")
    total = sum(r["kept"] for r in rows)
    if total == 0:
        print("! no vehicle kept: wrong label/image pairing, CRS, or --pixel-y; open a preview to check")
    if any(r["points"] or r["lines"] for r in rows):
        print("! points / lines skipped: rotated-box evaluation needs vehicle outlines (polygons)")
    if any(r["outside"] > r["kept"] for r in rows if r["kept"] or r["outside"]):
        print("! many features fall outside their image: check the pairing / CRS (normal for a shared .shp)")
    lens = [r["median_len_m"] for r in rows if r["median_len_m"]]
    if lens:
        med = float(np.median(lens))
        ok = 3.5 <= med <= 9.0
        print(f"median vehicle length {med:.1f} m ({'plausible' if ok else 'IMPLAUSIBLE - check the pixel spacing (slant vs ground range!)'};"
              f" SIVED: 5.3 m cars, 7.7 m military vehicles)")
    else:
        print("vehicle size in metres unknown: no pixel spacing (add --pixel-spacing row,col in ground range)")


if __name__ == "__main__":
    main()
