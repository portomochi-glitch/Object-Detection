"""SIVED: SAR Image dataset for VEhicle Detection (Lin et al., Remote Sensing 2023).

https://github.com/CAESAR-Radi/SIVED  -  1044 chips (512x512, uint8 JPG), 12,013
vehicles, rotated boxes in DOTA txt + VOC-style xml (with sensor/band/resolution).

Layout after unzip::

    SIVED/
      Annotations/<stem>.xml            # source, band, resolution, polarization, rbndbox
      ImageSets/images/{train,valid,test}/<stem>.jpg
      ImageSets/labelTxt/{train,valid,test}/<stem>.txt   # DOTA polygons, class 'Vehicle'
      JPEGImages/, VisualImage/

Pixel spacing: the xml gives *resolution* (FARAD/MiniSAR 0.1 m, MSTAR 0.3 m).
MSTAR chips are stored at their native ~0.202 m pixel spacing (0.3 m resolution,
oversampled) - measured vehicle lengths in SIVED's MSTAR chips (~38 px ~ 7.6 m for
T-72/BMP-class vehicles) confirm this - so we use ``spacing_by_source`` overrides
from the config, falling back to the xml resolution.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from ..labels import read_sived_xml
from . import Item

LFS_URL = "https://media.githubusercontent.com/media/CAESAR-Radi/SIVED/main/SIVED.zip"
GDRIVE_FOLDER = "https://drive.google.com/drive/folders/1ntqNSMQqMwu8RE4uK2z632cMQEi4yid6"
DEFAULT_SPACING = {"MSTAR": 0.202, "FARAD": 0.1, "MiniSAR": 0.1}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def download(dest: str | Path = "data/raw") -> Path:
    """Download + unzip SIVED into ``dest/SIVED``. Tries GitHub LFS, then Google Drive."""
    dest = Path(dest)
    root = dest / "SIVED"
    if (root / "ImageSets").exists():
        print(f"SIVED already present at {root}")
        return root
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "SIVED.zip"
    if not zpath.exists() or zpath.stat().st_size < 1_000_000:
        try:
            _http_download(LFS_URL, zpath)
        except Exception as e:  # noqa: BLE001
            print(f"GitHub LFS download failed ({e}); trying Google Drive via gdown ...")
            try:
                import gdown  # type: ignore
            except ImportError as ie:
                raise RuntimeError("pip install gdown, or download SIVED.zip manually from "
                                   f"{GDRIVE_FOLDER} into {dest}") from ie
            out = gdown.download_folder(GDRIVE_FOLDER, output=str(dest / "gdrive"), quiet=False)
            zips = [Path(p) for p in (out or []) if str(p).endswith(".zip")]
            if not zips:
                raise RuntimeError(f"No zip found in Google Drive folder; download manually from {GDRIVE_FOLDER}")
            shutil.move(str(zips[0]), zpath)
    if zipfile.is_zipfile(zpath) is False:
        raise RuntimeError(f"{zpath} is not a zip (git-lfs quota/pointer?). Download manually from {GDRIVE_FOLDER}")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            target = (root / m.filename).resolve()
            if not str(target).startswith(str(root.resolve())):  # zip-slip guard
                raise RuntimeError(f"Unsafe path in zip: {m.filename}")
        z.extractall(root)
    # Some archives nest an extra 'SIVED/' folder
    nested = root / "SIVED"
    if nested.is_dir() and (nested / "ImageSets").exists():
        for p in nested.iterdir():
            shutil.move(str(p), root / p.name)
        nested.rmdir()
    print(f"SIVED ready at {root}")
    return root


def _http_download(url: str, out: Path, chunk: int = 1 << 20) -> None:
    import urllib.request

    from tqdm import tqdm

    with urllib.request.urlopen(url) as r:  # noqa: S310 - fixed https URL
        total = int(r.headers.get("Content-Length") or 0)
        with open(out, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=out.name) as bar:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                f.write(buf)
                bar.update(len(buf))


def list_items(cfg: dict) -> list[Item]:
    root = Path(cfg["path"])
    if not (root / "ImageSets").exists():
        raise FileNotFoundError(f"SIVED not found at {root}. Run: sarvd download sived --dest {root.parent}")
    spacing_by_source = {**DEFAULT_SPACING, **(cfg.get("spacing_by_source") or {})}
    override = cfg.get("pixel_spacing")
    # optional re-split: JSON {stem: train|val|test}, e.g. configs/splits/sived_scene_split.json
    # (scene-grouped, see scripts/sived_leak_check.py); stems not listed keep the official split
    resplit = json.loads(Path(cfg["split_file"]).read_text()) if cfg.get("split_file") else {}
    items = []
    for split_dir in sorted((root / "ImageSets" / "images").iterdir()):
        official = SPLITS.get(split_dir.name)
        if official is None:
            continue
        for img in sorted(split_dir.glob("*.jpg")):
            split = SPLITS.get(resplit.get(img.stem, official), official)
            lbl = root / "ImageSets" / "labelTxt" / split_dir.name / f"{img.stem}.txt"  # files stay in official folders
            xml = root / "Annotations" / f"{img.stem}.xml"
            meta = read_sived_xml(xml) if xml.exists() else {}
            src = meta.get("source") or img.stem.split("_")[0]
            band = meta.get("band", "")
            sp = override or spacing_by_source.get(src) or float(meta.get("resolution", 0) or 0) or None
            items.append(Item(img, lbl if lbl.exists() else None, split,
                              (float(sp), float(sp)) if sp else None, f"{src}-{band}" if band else src))
    return items
