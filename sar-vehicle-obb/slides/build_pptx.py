"""Build slides/sarvd_overview.pptx (native PowerPoint tables and charts) from the benchmark summaries in slides/data/.

    pip install python-pptx
    python slides/build_pptx.py

Result tables and charts are filled from slides/data/*.json; missing results are shown as amber "TBD" cells:
  scene_ab_summary.json       sarvd_runs/scene_robust/bench/<ts>/summary.json   (baseline vs robust, all engines)
  scene_stress_summary.json   sarvd_runs/scene_robust/stress/<ts>/summary.json  (spacing grid, severity sweeps)
  loso_minisar_summary.json   sarvd_runs/loso_minisar/bench/<ts>/summary.json   (unseen sensor)       -> Results 6
  minisar_adapt_summary.json  sarvd_runs/minisar_adapt/bench/<ts>/summary.json (harmonise / few-shot) -> Results 7
  official_summary.json       sarvd_runs/bench/<ts>/summary.json                (official SIVED split)  -> Results 8
"""
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).parent
DATA, FIG = HERE / "data", HERE / "figures"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sarvd_overview.pptx"  # optional output path
DATE = "30 Nov 2026"

# palette: deep radar navy dominates, steel and ice support, teal accent; charts use the validated
# blue / orange pair (robust / baseline) from the dataviz reference palette
NAVY, STEEL, ICE, TEAL = "0B1F33", "1F3A56", "EAF0F6", "0E9F9A"
AMBER, WHITE, TEXT, MUTED = "F2A900", "FFFFFF", "1A1A1A", "5F6B76"
ROBUST, BASE = "257DE0", "F47230"
LINE4 = ["257DE0", "F47230", "00B894", "B07D00"]
FONT, MONO = "Calibri", "Courier New"


def rgb(h):
    return RGBColor.from_string(h)


def load(name):
    p = DATA / name
    return {r["id"]: r for r in json.loads(p.read_text())} if p.exists() else None


AB, ST, LOSO, OFF, ADAPT = (load(n) for n in ("scene_ab_summary.json", "scene_stress_summary.json",
                                              "loso_minisar_summary.json", "official_summary.json",
                                              "minisar_adapt_summary.json"))

ADAPT_BULLETS = [  # conclusions of Results 7 (minisar_adapt bench 20261129-234439)
    [("A few labels close the gap: ", {"bold": True}),
     ("20 labelled images (158 vehicles): 0.69 → 0.88 at 0.15 m, 0.67 → 0.86 at 0.25 m; on the 10 scene-test "
      "images 0.95 / 0.91, matching the robust model trained on all MiniSAR (0.95 / 0.88)", {})],
    [("Even 5 images (21 vehicles) help: ", {"bold": True}), ("+0.07 at 0.15 m, +0.09 at 0.25 m; 30 epochs, ~18 min on an L4", {})],
    [("Contrast harmonisation alone does not help here: ", {"bold": True}),
     ("MiniSAR is already 8-bit display data; re-fitting it costs 0.01-0.06, and the 0.5 m spacing picked from "
      "texture is the worst (0.24) - keep 0.15-0.25 m", {})]]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
L_TITLE_ONLY, L_BLANK = prs.slide_layouts[5], prs.slide_layouts[6]
SW = 13.333


# ----------------------------------------------------------------------------------------------- helpers
def text(slide, x, y, w, h, runs, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         font=FONT, name=None):
    """runs: str | list of paragraphs; a paragraph is str or list of (text, {bold, color, size, font})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for t, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size = o.get("font", font), Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=TEXT, space=6):
    """items: str or (str, level) or list-of-runs; real bullet characters (no literal bullets in text)."""
    tb = text(slide, x, y, w, h, [""], size=size, color=color)
    tf = tb.text_frame
    first = True
    for it in items:
        lvl = 0
        if isinstance(it, tuple) and isinstance(it[1], int):
            it, lvl = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        for t, o in ([(it, {})] if isinstance(it, str) else it):
            r = p.add_run()
            r.text = t
            r.font.name, r.font.size = o.get("font", FONT), Pt(o.get("size", size - 2 * lvl))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = rgb(o.get("color", color))
        p.space_after = Pt(space)
        pPr = p._p.get_or_add_pPr()
        indent = 0.25 + 0.3 * lvl
        pPr.set("marL", str(Inches(indent)))
        pPr.set("indent", str(-Inches(0.22)))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•" if lvl == 0 else "–"})
        pPr.append(bu)
    return tb


def box(slide, x, y, w, h, fill=ICE, line=None, radius=0.08, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = radius
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def circle_num(slide, x, y, n, fill=TEAL, d=0.42):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.name = Pt(15), True, FONT
    r.font.color.rgb = rgb(WHITE)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def arrow(slide, x, y, w=0.32, h=0.28, color=MUTED):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(color)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def picture(slide, path, x, y, w=None, h=None, alt=""):
    iw, ih = Image.open(path).size
    if w and h:  # fit inside the box, keep aspect, centre
        sc = min(w / iw, h / ih)
        pw, ph = iw * sc, ih * sc
        x, y, w, h = x + (w - pw) / 2, y + (h - ph) / 2, pw, ph
    elif w:
        h = w * ih / iw
    else:
        w = h * iw / ih
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def new_slide(title, section, dark=False, notes=""):
    s = prs.slides.add_slide(L_TITLE_ONLY)
    if dark:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(NAVY)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.35), Inches(10.4), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    r.font.size, r.font.bold, r.font.name = Pt(34), True, FONT
    r.font.color.rgb = rgb(WHITE if dark else NAVY)
    # motif: section chip top right
    chip = box(s, SW - 2.35, 0.55, 1.75, 0.42, fill=TEAL if not dark else STEEL, radius=0.5, name="section chip")
    ctf = chip.text_frame
    ctf.margin_top = ctf.margin_bottom = 0
    cp = ctf.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run()
    cr.text = section.upper()
    cr.font.size, cr.font.bold, cr.font.name = Pt(12), True, FONT
    cr.font.color.rgb = rgb(WHITE)
    ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
    # footer
    n = len(prs.slides)
    text(s, 0.6, 7.02, 8, 0.3, f"sarvd · SAR vehicle OBB detection · {DATE}", size=10,
         color="9FB3C8" if dark else MUTED, name="footer")
    text(s, SW - 1.4, 7.02, 0.8, 0.3, str(n), size=10, color="9FB3C8" if dark else MUTED, align=PP_ALIGN.RIGHT,
         name="slide number")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def fmt(v, nd=3):
    return "TBD" if v is None else f"{v:.{nd}f}"


def table(slide, x, y, w, rows, col_w=None, size=13, row_h=0.36, header_fill=NAVY, bold_cells=(), first_col_w=None,
          name=None):
    """rows[0] = header. Cells equal to 'TBD' get an amber fill. bold_cells: set of (r, c)."""
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    if name:
        shp.name = name
    tbl = shp.table
    tbl.first_row = True
    tbl.horz_banding = False
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            val = str(rows[r][c])
            cell.text = ""
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name, run.font.size = FONT, Pt(size)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
                run.font.bold, run.font.color.rgb = True, rgb(WHITE)
            elif val == "TBD":
                cell.fill.fore_color.rgb = rgb("FCE7B0")
                run.font.bold, run.font.color.rgb = True, rgb("6B4E00")
            else:
                cell.fill.fore_color.rgb = rgb(WHITE if r % 2 else "F4F7FA")
                run.font.color.rgb = rgb(TEXT)
                run.font.bold = (r, c) in bold_cells
    return tbl


def best_cells(rows, cols, start=1):
    """bold the max of each numeric column (ignores TBD)."""
    out = set()
    for c in cols:
        vals = [(float(rows[r][c]), r) for r in range(start, len(rows)) if rows[r][c] not in ("TBD", "-", "")]
        if vals:
            m = max(v for v, _ in vals)
            out |= {(r, c) for v, r in vals if v == m}
    return out


def style_chart(ch, legend=True, size=12):
    ch.font.size, ch.font.name = Pt(size), FONT
    ch.font.color.rgb = rgb(MUTED)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E3E8EE")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    return ch


def color_series(s, hexc, line=True, marker=True):
    if line:
        s.format.line.color.rgb = rgb(hexc)
        s.format.line.width = Pt(2.25)
    if marker:
        s.marker.style = XL_MARKER_STYLE.CIRCLE
        s.marker.size = 8
        s.marker.format.fill.solid()
        s.marker.format.fill.fore_color.rgb = rgb(hexc)
        s.marker.format.line.color.rgb = rgb(WHITE)
    s.smooth = False


def chart_title(ch, t, size=14):
    ch.has_title = True
    ch.chart_title.text_frame.text = t
    p = ch.chart_title.text_frame.paragraphs[0]
    p.runs[0].font.size, p.runs[0].font.bold = Pt(size), True
    p.runs[0].font.color.rgb = rgb(TEXT)
    p.runs[0].font.name = FONT


def callout(slide, x, y, w, h, big, small, fill=ICE, big_color=NAVY, big_size=40):
    box(slide, x, y, w, h, fill=fill)
    text(slide, x + 0.2, y + 0.12, w - 0.4, h * 0.5, big, size=big_size, bold=True, color=big_color)
    text(slide, x + 0.2, y + 0.15 + h * 0.48, w - 0.4, h * 0.5 - 0.2, small, size=14, color=TEXT)


ENG = [("yolo26s", "YOLO26s-OBB"), ("rcn_r18", "RotCenterNet-R18"), ("rtmdet_r_s", "RTMDet-s scratch"),
       ("rtmdet_r_s_ft", "RTMDet-s DOTA fine-tune")]


def legend_row(slide, x, y, size=13, vertical=False):
    """Colour key of the example pictures (slides/make_examples.py)."""
    for i, (c, t) in enumerate((("28C83C", "found (matches a labelled vehicle)"), ("FF9600", "false detection"),
                                ("EB2828", "missed vehicle"))):
        dx, dy = (0, i * 0.4) if vertical else (i * 3.6, 0)
        box(slide, x + dx, y + dy + 0.1, 0.42, 0.13, fill=c, radius=0.0)
        text(slide, x + dx + 0.52, y + dy - 0.04, 3.0, 0.4, t, size=size)


# ------------------------------------------------------------------------------------------------- 1 title
s = prs.slides.add_slide(L_BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = rgb(NAVY)
text(s, 0.7, 1.7, 7.0, 1.8, "Oriented vehicle detection in SAR imagery", size=44, bold=True, color=WHITE)
text(s, 0.7, 3.55, 6.8, 1.0, "sarvd: data, models, results and how to use it on new data", size=22, color="CADCFC")
text(s, 0.7, 5.2, 6.5, 0.9, [[("Repository ", {}), ("sar-vehicle-obb", {"font": MONO, "size": 16})],
                             f"Status {DATE} · amber TBD cells are filled when the remaining runs finish"],
     size=16, color="9FB3C8")
picture(s, FIG / "detections_yolo26s_robust_FARAD_101.png", 8.25, 1.1, w=4.4, h=4.4,
        alt="YOLO26s robust detections (green) and ground truth (red) on a SIVED FARAD test image")
text(s, 8.25, 5.6, 4.4, 0.6, "YOLO26s robust on a scene-split test image (green: detections, red: ground truth)",
     size=11, color="9FB3C8")
s.notes_slide.notes_text_frame.text = ("Overview of the sar-vehicle-obb repository: what it does, how the data is "
                                       "prepared, the four detectors, the test results so far, and how to apply it "
                                       "to new data.")

# --------------------------------------------------------------------------------------- 2 executive summary
s = new_slide("Summary", "overview", notes=(
    "Headline numbers. Scene split = test scenes never seen in training. Future sensor = simulated stronger "
    "sidelobes, aliasing, ghosts and lower SNR at once."))
y0 = ab_y = 0.92
yolo, yolor = (AB or {}).get("yolo26s", {}), (AB or {}).get("yolo26s_robust", {})
stres = (ST or {}).get("yolo26s_robust", {})
stbase = (ST or {}).get("yolo26s", {})
cards = [
    (fmt(yolo.get("AP50@0.25"), 2), "AP50 of YOLO26s-OBB on new scenes at 0.25 m (scene-grouped SIVED split)"),
    (f"{fmt(stbase.get('rob_AP50[future_sensor]'), 2)} → {fmt(stres.get('rob_AP50[future_sensor]'), 2)}",
     "simulated future sensor: baseline → robust-trained model"),
    ("4 → 1", "four detectors behind one interface: same tiles, merging and evaluation"),
    (f"{fmt((ADAPT or {}).get('yolo26s_loso_robust', {}).get('AP50@0.25{fair}'), 2)} → "
     f"{fmt((ADAPT or {}).get('yolo26s_fs20', {}).get('AP50@0.25{fair}'), 2)}",
     "unseen sensor (MiniSAR): robust YOLO26s as is → fine-tuned on 20 labelled images, AP50 at 0.25 m"),
]
for i, (big, small) in enumerate(cards):
    x = 0.6 + i * 3.08
    tbd = big == "TBD"
    callout(s, x, 1.55, 2.85, 2.2, big, small, fill="FCE7B0" if tbd else ICE, big_color="6B4E00" if tbd else NAVY,
            big_size=30)
bullets(s, 0.6, 4.15, 12.1, 2.7, [
    [("Data: ", {"bold": True}), ("SIVED re-split by scene - the official split shares ground between train and test", {})],
    [("Best overall: ", {"bold": True}), ("YOLO26s-OBB, trained with SAR artifact augmentation (\"robust\") for any new sensor", {})],
    [("Permissive licence: ", {"bold": True}), ("Rotated RTMDet-s fine-tuned from DOTA - within 0.01-0.03 AP of YOLO up to 0.3 m", {})],
    [("New data: ", {"bold": True}), ("harmonise spacing and sidelobes, detect at 0.15-0.25 m; a new sensor needs ~20 labelled images", {})],
], size=17)

# ------------------------------------------------------------------------------------------------ 3 pipeline
s = new_slide("What the repository does", "overview", notes=(
    "Every step knows the pixel spacing. Models are trained at five spacings and run at a chosen target spacing. "
    "Engines only ever see 512 px uint8 tiles; tiling, merging and evaluation are shared, so comparisons are fair."))
steps = [("Image + pixel spacing", "GeoTIFF, SICD, NITF, PNG; spacing from metadata, sidecar or CLI"),
         ("Harmonise", "new sensors only: spacing, sidelobes, contrast fitted to SIVED"),
         ("Resample", "to the target spacing (0.1-0.5 m)"),
         ("Tile", "512 x 512 px, 50 % overlap"),
         ("Detect", "any engine: YOLO, RotCenterNet, RTMDet, CFAR"),
         ("Merge", "drop cut boxes, rotated NMS, back to native pixels"),
         ("Output", "DOTA txt, GeoJSON, PNG; AP per spacing / sensor")]
bw, gap = 1.58, 0.17
for i, (h, d) in enumerate(steps):
    x = 0.6 + i * (bw + gap)
    box(s, x, 1.75, bw, 2.35, fill=NAVY if i in (0, 6) else ICE)
    dark = i in (0, 6)
    text(s, x + 0.1, 1.85, bw - 0.2, 0.75, h, size=15, bold=True, color=WHITE if dark else NAVY)
    text(s, x + 0.1, 2.6, bw - 0.2, 1.45, d, size=12, color="DCE6F0" if dark else TEXT)
    if i < len(steps) - 1:
        arrow(s, x + bw - 0.02, 2.8, w=0.2, h=0.24)
box(s, 0.6, 4.5, 12.1, 2.25, fill="F4F7FA")
text(s, 0.85, 4.6, 5.5, 0.4, "Training side", size=16, bold=True, color=NAVY)
bullets(s, 0.85, 5.05, 5.6, 1.6, ["SIVED resampled to 0.1, 0.15, 0.25, 0.35, 0.5 m",
                                  "512 px tiles with 90 % overlap, one tile set for all engines",
                                  "optional SAR artifact augmentation (robust variant)"], size=14)
text(s, 6.85, 4.6, 5.5, 0.4, "Commands", size=16, bold=True, color=NAVY)
text(s, 6.85, 5.05, 5.7, 1.6, ["sarvd prepare | train | predict | eval",
                               "sarvd robustness | bench | convert | export",
                               "scripts/harmonize_sar.py (new data)"], size=14, font=MONO)

# --------------------------------------------------------------------------------------------------- 4 data
s = new_slide("Data: SIVED, re-split by scene", "data", notes=(
    "SIVED (Lin et al., Remote Sensing 2023): 1,044 chips with rotated boxes. The official split was made per chip; "
    "overlapping chips of one scene land in both train and test. The scene split groups overlapping images "
    "(579 pairs, found by phase correlation + vehicle matching and checked by SIFT + RANSAC) and keeps each group in "
    "one split."))
rows = [["sensor (band)", "native spacing", "images", "content"],
        ["FARAD (Ka, X)", "0.1 m", "621", "cars, urban and parking scenes"],
        ["MiniSAR (Ku)", "0.1 m", "100", "cars (Sandia airborne SAR)"],
        ["MSTAR (X)", "0.202 m", "323", "military vehicles in clutter"]]
table(s, 0.6, 1.6, 7.3, rows, col_w=[1.8, 1.5, 1.0, 3.0], size=14, row_h=0.45)
callout(s, 8.3, 1.6, 4.4, 1.85, "60 of 71", "official FARAD / MiniSAR test chips share ground with training chips")
bullets(s, 0.6, 3.75, 12.1, 3.0, [
    [("Scene-grouped split: ", {"bold": True}), ("579 overlapping image pairs found by two independent methods; "
                                                "overlapping images always stay in the same split", {})],
    [("Test set: ", {"bold": True}), ("103 images (61 FARAD, 10 MiniSAR, 32 MSTAR); proportions per sensor as in the "
                                     "official split", {})],
    [("Leave-one-sensor-out: ", {"bold": True}), ("train on FARAD + MSTAR, test on all 100 MiniSAR images - the "
                                                 "closest SIVED stand-in for a new sensor", {})],
    [("All results here use the scene split ", {"bold": True}), ("unless marked otherwise", {})],
], size=16)

# ------------------------------------------------------------------------------------------- 5 preprocessing
s = new_slide("Pre-processing for training", "data", notes=(
    "sarvd prepare builds one tiled multi-scale dataset in YOLO-OBB format that all engines share. Test images are "
    "not tiled: evaluation runs full-image tiled inference and merging, exactly as in deployment."))
cards = [("Read", "image, rotated boxes (SIVED xml / DOTA txt) and the true pixel spacing per sensor"),
         ("Artifacts (robust)", "physical SAR artifacts injected at native resolution in 30 % of image-scales"),
         ("Resample", "image + boxes to 0.1, 0.15, 0.25, 0.35, 0.5 m; skip > 2x upsampling; drop objects < 3 px"),
         ("Tile", "512 x 512 px; train 90 % / val 50 % overlap; keep clipped vehicles ≥ 50 % visible"),
         ("Balance", "10 % of empty tiles kept as negatives; small images shelf-packed, never stretched"),
         ("Write", "YOLO-OBB tiles + dataset.yaml, shared by all engines; test images kept whole (manifest)")]
for i, (h, d) in enumerate(cards):
    cx, cy = 0.6 + (i % 3) * 4.1, 1.6 + (i // 3) * 2.45
    box(s, cx, cy, 3.85, 2.2, fill=ICE)
    circle_num(s, cx + 0.2, cy + 0.2, i + 1)
    text(s, cx + 0.75, cy + 0.2, 3.0, 0.45, h, size=17, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, cx + 0.2, cy + 0.8, 3.5, 1.35, d, size=14)
text(s, 0.6, 6.5, 12.1, 0.4, "Non-uint8 inputs (float, uint16, complex) are mapped dB → percentile stretch; "
     "data from other sensors is harmonised first (see 'New data').", size=13, color=MUTED)

# ---------------------------------------------------------------------------------------------- 6 spacing
s = new_slide("Pixel spacing vs target spacing", "data", notes=(
    "The detector learnt vehicle sizes in pixels at each training spacing. Resampling the input to a target "
    "spacing makes a vehicle the size the model expects. A wrong pixel spacing (for example slant instead of "
    "ground range) gives vehicles the wrong size and must be fixed first."))
for i, (h, what, src, wrong) in enumerate([
        ("Pixel spacing", "a property of your image: ground metres per pixel", "SICD / GeoTIFF metadata, sidecar json, "
         "--pixel-spacing", "vehicles get the wrong size → misses and false alarms; fix this first"),
        ("Target spacing", "your choice: the grid the detector looks at", "one of the training spacings; harmonize "
         "recommends one", "only an accuracy / speed trade-off")]):
    x = 0.6 + i * 4.35
    box(s, x, 1.6, 4.1, 3.6, fill=ICE)
    text(s, x + 0.25, 1.75, 3.6, 0.5, h, size=20, bold=True, color=NAVY)
    text(s, x + 0.25, 2.3, 3.6, 2.8, [[("What  ", {"bold": True}), (what, {})], "",
                                      [("From  ", {"bold": True}), (src, {})], "",
                                      [("If wrong  ", {"bold": True}), (wrong, {})]], size=14)
box(s, 9.35, 1.6, 3.35, 3.6, fill=NAVY)
text(s, 9.6, 1.75, 2.9, 0.4, "Example", size=16, bold=True, color="CADCFC")
text(s, 9.6, 2.2, 2.9, 0.9, "45 px → 18 px", size=30, bold=True, color=WHITE)
text(s, 9.6, 3.15, 2.9, 1.9, "a 4.5 m car at 0.1 m/px is resampled to 18 px at target 0.25 m - the size the model "
     "saw in training at 0.25 m", size=14, color="DCE6F0")
bullets(s, 0.6, 5.5, 12.1, 1.3, [
    "Boxes are mapped back to native pixels after detection; outputs keep the original geometry",
    [("Keep the pixel spacing true ", {"bold": True}), ("(ground range, not slant range: --ground for SICD) and vary "
                                                        "only the target spacing", {})]], size=15)

# --------------------------------------------------------------------------------------------- 7 augmentation
s = new_slide("Augmentation", "data", notes=(
    "Geometric augmentation is limited to what is physical for SAR. The robust variant adds simulated sidelobes, "
    "ghosts, aliasing, movers, RFI and noise, both offline (30 % of training image-scales) and online every epoch."))
cols = [("Geometric (all engines)", ["±25 % scale, ±10° rotation", "flips (azimuth / range), mosaic",
                                     "no shear, perspective, mix-up or colour jitter"]),
        ("SAR radiometric (online)", ["speckle 1-4 looks, gain ±4 dB", "contrast, gamma, blur",
                                      "noise floor, JPEG"]),
        ("Robust variant", ["offline artifacts in 30 % of image-scales", "online: sidelobes p 0.3, ghosts 0.15, aliasing 0.15",
                            "for data with stronger sidelobes / aliasing"])]
for i, (h, items) in enumerate(cols):
    x = 0.6 + i * 4.1
    box(s, x, 1.55, 3.85, 2.25, fill=ICE if i < 2 else NAVY)
    text(s, x + 0.2, 1.65, 3.5, 0.45, h, size=17, bold=True, color=NAVY if i < 2 else WHITE)
    bullets(s, x + 0.1, 2.15, 3.65, 1.6, items, size=14, color=TEXT if i < 2 else "DCE6F0", space=3)
picture(s, FIG / "augmentation_examples.jpg", 0.6, 3.98, w=12.1, h=2.6,
        alt="Three SIVED tiles: clean and with simulated sidelobes, strong sidelobes, rectangular sidelobes, aliasing, "
            "ambiguities and the online versions")
text(s, 0.6, 6.62, 12.1, 0.3, "Left to right: clean, own sidelobes, strong sidelobes, rect. sidelobes, aliasing, "
     "ghosts | online sidelobes, ghosts, aliasing", size=10, color=MUTED)

# ------------------------------------------------------------------------------------------------- 8 models
s = new_slide("Models and backbones", "models", notes=(
    "Params from the benchmark. YOLO26s and RTMDet-s start from DOTA (aerial optical) weights, RotCenterNet from "
    "ImageNet ResNet-18 with a 1-channel stem. RTMDet trained from scratch collapsed at coarse spacing; fine-tuning "
    "the official DOTA checkpoint with strong augmentation, fp32 and EMA fixed it."))
rows = [["engine", "model", "backbone", "neck / head", "init", "params", "licence"],
        ["ultralytics", "YOLO26s-OBB", "CSP (C3k2) + SPPF + C2PSA", "FPN-PAN, OBB head (angle regression)",
         "DOTA", "10.5 M", "AGPL-3.0"],
        ["native", "RotCenterNet", "ResNet-18, 1-channel stem (or own foundation model)",
         "FPN to stride 4; heatmap, size, angle (cos 2θ, sin 2θ), offset; no NMS", "ImageNet", "11.7 M", "own code"],
        ["mmrotate", "Rotated RTMDet-s", "CSPNeXt-s", "CSPNeXt-PAFPN, RTMDet-R head, rotated IoU loss",
         "DOTA (fine-tune)", "8.9 M", "Apache-2.0"],
        ["cfar", "CA-CFAR", "-", "cell-averaging CFAR → morphology → size / shape gate in metres",
         "grid search", "-", "own code"]]
table(s, 0.6, 1.55, 12.1, rows, col_w=[1.25, 1.7, 2.45, 3.4, 1.35, 0.85, 1.1], size=13, row_h=0.78)
callout(s, 0.6, 5.65, 3.9, 1.2, "0.63 → 0.89", "", big_size=28)
text(s, 0.8, 6.3, 3.6, 0.5, "RTMDet AP50 at 0.25 m: scratch → DOTA fine-tune", size=12)
bullets(s, 4.8, 5.7, 7.9, 1.2, [
    "Fine-tune recipe (DOTA weights, strong aug, fp32, EMA) is now the default in the Colab configs",
    "The native engine accepts a custom foundation-model backbone (backbone: config section)"], size=14)

# -------------------------------------------------------------------------------------------- 9 data interface
s = new_slide("How the data reaches each model", "models", notes=(
    "One prepared tile set feeds every engine, so training data is identical. Inference is the same code path for "
    "all engines: the engine only maps a uint8 tile to oriented boxes."))
rows = [["engine", "training input", "inference input"],
        ["YOLO26s-OBB", "shared YOLO-OBB tiles directly (dataset.yaml, corners normalised 0-1); grey → 3 channels", "uint8 tile"],
        ["RotCenterNet", "the same tiles read as 1-channel grey; Gaussian centre heatmap targets at stride 4", "uint8 tile"],
        ["RTMDet-s", "the same tiles mirrored to DOTA layout (annfiles, pixel polygons, slivers < 2 px dropped); ImageNet normalisation", "uint8 tile"],
        ["CA-CFAR", "validation tiles only, to grid-search thresholds", "uint8 tile → dB"]]
table(s, 0.6, 1.55, 12.1, rows, col_w=[1.9, 8.4, 1.8], size=13, row_h=0.55)
text(s, 0.6, 4.55, 12.1, 0.4, "Common inference path (TiledDetector, identical for every engine)", size=16, bold=True,
     color=NAVY)
flow = ["image", "resample to target spacing", "512 px tiles, 50 % overlap", "engine → OBBs per tile",
        "drop cut boxes", "rotated NMS", "native pixels → DOTA / GeoJSON / AP"]
fw = 1.6
for i, f in enumerate(flow):
    x = 0.6 + i * (fw + 0.15)
    b = box(s, x, 5.1, fw, 1.2, fill=ICE if i not in (3,) else TEAL)
    text(s, x + 0.08, 5.15, fw - 0.16, 1.1, f, size=13, bold=i == 3, color=WHITE if i == 3 else TEXT,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if i < len(flow) - 1:
        arrow(s, x + fw - 0.01, 5.6, w=0.17, h=0.2)

# ---------------------------------------------------------------------------------------------- 10 training
s = new_slide("Training setup", "models", notes=(
    "Colab L4 GPU; runs, logs and benchmarks go to Google Drive so they survive disconnects. Each model was trained "
    "twice on the scene split, baseline and robust, so every comparison is like for like."))
rows = [["engine", "epochs", "batch", "optimisation", "time per run (L4)"],
        ["YOLO26s-OBB", "100", "32", "AdamW, cosine LR, mosaic off for last 15 epochs", "~40-50 min"],
        ["RotCenterNet-R18", "100", "32", "AdamW, focal + L1 losses", "~25 min"],
        ["RTMDet-s", "72", "16", "fp32, grad-clip 35, EMA, strong aug (mosaic off last 15), DOTA start", "~2 h"]]
table(s, 0.6, 1.55, 12.1, rows, col_w=[2.2, 1.0, 0.9, 5.9, 2.1], size=14, row_h=0.55)
for i, (big, small) in enumerate([("2x", "every model trained as baseline and robust"),
                                  ("AP50", "rotated IoU ≥ 0.5 on whole test images, per spacing and per sensor"),
                                  ("Drive", "checkpoints and results survive Colab disconnects; runs resume")]):
    callout(s, 0.6 + i * 4.1, 4.1, 3.85, 2.3, big, small, big_size=36)

# ------------------------------------------------------------------------------------------ 11 clean results
s = new_slide("Results 1 - clean accuracy (scene split)", "results", notes=(
    "AP50 on the 103 scene-split test images. Speeds are Colab L4 for one 512 px tile, not Jetson. Differences of "
    "0.01-0.02 may be noise on this test set (no confidence intervals yet). CFAR is not in this benchmark yet."))
names = [("yolo26s", "YOLO26s-OBB"), ("yolo26s_robust", "YOLO26s-OBB robust"), ("rcn_r18", "RotCenterNet-R18"),
         ("rcn_r18_robust", "RotCenterNet-R18 robust"), ("rtmdet_r_s", "RTMDet-s scratch"),
         ("rtmdet_r_s_robust", "RTMDet-s scratch robust"), ("rtmdet_r_s_ft", "RTMDet-s DOTA fine-tune"),
         ("rtmdet_r_s_ft_robust", "RTMDet-s fine-tune robust"), ("cfar", "CA-CFAR")]
rows = [["model", "0.15 m", "0.25 m", "0.35 m", "ms / tile (b16)", "licence"]]
lic = {"yolo": "AGPL-3.0", "rcn_": "own code", "rtmd": "Apache-2.0", "cfar": "own code"}
for k, n in names:
    r = (AB or {}).get(k, {})
    rows.append([n, fmt(r.get("AP50@0.15")), fmt(r.get("AP50@0.25")), fmt(r.get("AP50@0.35")),
                 fmt(r.get("ms_tile_b16"), 1), lic[k[:4]]])
table(s, 0.6, 1.5, 8.6, rows, col_w=[2.9, 1.0, 1.0, 1.0, 1.5, 1.2], size=13, row_h=0.47,
      bold_cells=best_cells(rows, [1, 2, 3]))
callout(s, 9.55, 1.5, 3.15, 1.6, "0.921", "best at 0.25 m: YOLO26s-OBB", big_size=32)
callout(s, 9.55, 3.3, 3.15, 1.6, "4x", "RTMDet is ~4x slower per tile than YOLO / RotCenterNet", big_size=32)
callout(s, 9.55, 5.1, 3.15, 1.6, "≤ 0.02", "AP cost of robust training on clean images", big_size=32)

# ----------------------------------------------------------------------------------- 11b example: detectors
s = new_slide("Example - three detectors on an unseen test scene", "results", notes=(
    "FARAD_606 from the scene-split test set (ground never seen in training), robust variants, detection at 0.25 m, "
    "operating threshold 0.25. Picked because its counts are typical, not the best case. Rendered by "
    "slides/make_examples.py from the detections saved by the benchmark."))
picture(s, FIG / "ex_models_clean.png", 0.6, 1.4, w=12.1, h=4.75,
        alt="The same FARAD test image with detections of YOLO26s, RotCenterNet and RTMDet: found 14, 11 and 11 of 16 vehicles")
legend_row(s, 0.9, 6.3)

# ------------------------------------------------------------------------------------------ 12 robustness
s = new_slide("Results 2 - robustness to SAR artifacts (0.25 m)", "results", notes=(
    "AP50 at 0.25 m under simulated artifacts. Robust training recovers 0.15-0.20 under sidelobes and 0.08-0.11 "
    "under ghosts for every engine. Heavily moving vehicles (displaced and smeared) remain unsolved."))
cols = [("clean", "clean"), ("sidelobes_self", "own sidelobes"), ("sidelobes_self_heavy", "strong sidelobes"),
        ("aliasing", "aliasing"), ("ambiguity", "ghosts"), ("moving_heavy", "heavy movers")]
rows = [["model"] + [c for _, c in cols]]
for k, n in [("yolo26s", "YOLO26s"), ("yolo26s_robust", "YOLO26s robust"), ("rcn_r18", "RotCenterNet"),
             ("rcn_r18_robust", "RotCenterNet robust"), ("rtmdet_r_s_ft", "RTMDet-s fine-tune"),
             ("rtmdet_r_s_ft_robust", "RTMDet-s fine-tune robust")]:
    r = (AB or {}).get(k, {})
    rows.append([n] + [fmt(r.get(f"rob_AP50[{c}]")) for c, _ in cols])
table(s, 0.6, 1.5, 12.1, rows, col_w=[2.9] + [1.53] * 6, size=14, row_h=0.5, bold_cells=best_cells(rows, range(1, 7)))
for i, (big, small) in enumerate([("+0.15-0.20", "AP recovered by robust training under sidelobes"),
                                  ("+0.08-0.11", "recovered under azimuth ambiguities (ghosts)"),
                                  ("0.10-0.24", "heavily moving vehicles: unsolved for every model")]):
    callout(s, 0.6 + i * 4.1, 5.15, 3.85, 1.65, big, small, big_size=28)

# ------------------------------------------------------------------------------------------ 13 spacing chart
s = new_slide("Results 3 - accuracy vs target spacing", "results", notes=(
    "Robust models over a fine spacing grid. 0.2 and 0.3 m were never trained on and interpolate smoothly. All "
    "models drop at 0.5 m; fine-tuned RTMDet the most, while it is the best at the finest spacing."))
if ST:
    cd = XyChartData()
    sp = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5]
    for (k, n) in ENG:
        r = ST.get(k + "_robust")
        if r:
            ser = cd.add_series(n + " robust")
            for v in sp:
                ser.add_data_point(v, r.get(f"AP50@{v}"))
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(0.6), Inches(1.45), Inches(8.3), Inches(5.4), cd)
    ch = style_chart(gf.chart)
    for ser, c in zip(ch.series, LINE4):
        color_series(ser, c)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.45, 1.0
    ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.00", False
    ca = ch.category_axis
    ca.minimum_scale, ca.maximum_scale, ca.major_unit = 0.05, 0.55, 0.05
    ca.tick_labels.number_format, ca.tick_labels.number_format_is_linked = "0.00", False
    ca.has_major_gridlines = False
    ca.has_title = True
    ca.axis_title.text_frame.text = "target spacing (m/px) - 0.2 and 0.3 m never trained on"
    ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    va = ch.value_axis
    va.has_title = True
    va.axis_title.text_frame.text = "AP50, scene-split test set"
    va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
bullets(s, 9.2, 1.6, 3.5, 5.2, [
    [("Off-grid is fine: ", {"bold": True}), ("0.2 and 0.3 m sit between their trained neighbours", {})],
    [("0.15-0.25 m ", {"bold": True}), ("is the sweet spot for every model", {})],
    [("0.5 m hurts: ", {"bold": True}), ("YOLO 0.77, RotCenterNet 0.73, RTMDet 0.60", {})],
    [("RTMDet fine-tune ", {"bold": True}), ("is best at 0.1 m (0.956) but weakest at 0.5 m", {})],
], size=15)

# ----------------------------------------------------------------------------------------- 14 severity charts
s = new_slide("Results 4 - accuracy vs artifact severity (YOLO26s)", "results", notes=(
    "Fixed-severity sweeps at 0.25 m, baseline vs robust YOLO26s; the other engines behave the same way (see the "
    "stress summary). The pipeline itself does not hurt: normally weighted sidelobes give 0.919, the same as clean."))
sweeps = [("Own-scatterer sidelobes (PSLR dB)", [("clean", "none"), ("sl_pslr_m20", "-20"), ("sl_pslr_m16", "-16"),
                                                 ("sl_pslr_m13", "-13"), ("sl_pslr_m10", "-10")]),
          ("Aliasing (decimation factor)", [("clean", "none"), ("alias_x1_5", "x1.5"), ("alias_x2", "x2"),
                                            ("alias_x3", "x3")]),
          ("Azimuth ambiguities (AASR dB)", [("clean", "none"), ("amb_m16", "-16"), ("amb_m12", "-12"),
                                             ("amb_m8", "-8")])]
if ST:
    for i, (title, pts) in enumerate(sweeps):
        cd = CategoryChartData()
        cd.categories = [lbl for _, lbl in pts]
        for suf, n in (("", "baseline"), ("_robust", "robust")):
            cd.add_series(n, [round(ST["yolo26s" + suf].get(f"rob_AP50[{k}]"), 2) for k, _ in pts])
        gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6 + i * 4.1), Inches(1.45), Inches(3.9),
                                Inches(4.3), cd)
        ch = style_chart(gf.chart, size=12)
        chart_title(ch, title, size=13)
        for ser, c in zip(ch.series, (BASE, ROBUST)):
            color_series(ser, c)
            pt = ser.points[len(pts) - 1]
            pt.data_label.has_text_frame = False
            pt.data_label.show_value = True
            pt.data_label.position = XL_LABEL_POSITION.RIGHT
            pt.data_label.number_format, pt.data_label.number_format_is_linked = "0.00", False
            pt.data_label.font.size = Pt(12)
        ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.4, 1.0
        ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.0", False
        ch.category_axis.tick_labels.font.size = Pt(12)
for i, (big, small) in enumerate([("0.92 → 0.61", "baseline at -10 dB sidelobes; robust keeps 0.87"),
                                  ("0.83 → 0.87", "x3 aliasing: baseline → robust"),
                                  ("0.50 → 0.79", "-8 dB ghosts: baseline → robust")]):
    callout(s, 0.6 + i * 4.1, 5.95, 3.9, 0.95, big, "", big_size=22)
    text(s, 2.65 + i * 4.1, 6.05, 1.8, 0.8, small, size=11, anchor=MSO_ANCHOR.MIDDLE)

# ----------------------------------------------------------------------------------------- 15 future sensor
s = new_slide("Results 5 - the expected future sensor", "results", notes=(
    "future_sensor combines stronger sidelobes (PSLR -14 to -11 dB), aliasing (x1.5-2), ghosts (-20 to -14 dB) and "
    "a lower SNR; future_sensor_heavy is a worst case. Baseline models lose 40-60 % of their accuracy; robust models "
    "keep about 90 %."))
if ST:
    cd = CategoryChartData()
    cd.categories = ["YOLO26s", "RotCenterNet", "RTMDet scratch", "RTMDet fine-tune"]
    for suf, n in (("", "baseline"), ("_robust", "robust")):
        cd.add_series(n, [ST.get(k + suf, {}).get("rob_AP50[future_sensor]") for k, _ in ENG])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.45), Inches(7.6), Inches(5.0), cd)
    ch = style_chart(gf.chart)
    chart_title(ch, "AP50 at 0.25 m on 'future sensor' images")
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -5
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.00", False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(12)
    for ser, c in zip(ch.series, (BASE, ROBUST)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(c)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 1.0
    ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.0", False
picture(s, FIG / "stress_scenarios.png", 8.5, 1.5, w=4.2, h=2.8,
        alt="A FARAD tile clean and with simulated sidelobes, aliasing, ghosts, future sensor and future sensor heavy")
text(s, 8.5, 4.3, 4.2, 0.5, "Clean, -13 dB sidelobes, x2 aliasing | -12 dB ghosts, future sensor, heavy", size=10,
     color=MUTED)
heavy = [ST.get(k, {}).get("rob_AP50[future_sensor_heavy]") for k in ("yolo26s", "yolo26s_robust")] if ST else [None, None]
callout(s, 8.5, 4.9, 4.2, 1.55, f"{fmt(heavy[0], 2)} → {fmt(heavy[1], 2)}", "", big_size=28)
text(s, 8.7, 5.75, 3.9, 0.6, "YOLO26s on the worst-case 'heavy' variant: baseline → robust", size=12)

# ----------------------------------------------------------------------------------- 15b example: artifacts
s = new_slide("Example - the same scene with simulated artifacts", "results", notes=(
    "FARAD_606 (scene-split test), YOLO26s baseline (top) and robust (bottom) at 0.25 m. The artifacts are "
    "regenerated exactly as in the stress test. Sidelobes: the robust model keeps its detections. Ghosts: both "
    "models fire on ghost copies of the vehicles (false), the robust one about half as often. Future sensor: the "
    "baseline finds 6 of 16, the robust model 11 - close to the average change over the test set (recall 0.48 -> 0.81)."))
picture(s, FIG / "ex_artifacts.png", 0.6, 1.3, w=12.1, h=5.05,
        alt="Baseline and robust YOLO26s on one FARAD image: clean, -10 dB sidelobes, -8 dB ghosts and future sensor")
legend_row(s, 0.9, 6.45)

# ------------------------------------------------------------------------------------------- 16 unseen sensor
s = new_slide("Results 6 - unseen sensor (MiniSAR held out)", "results", notes=(
    "YOLO26s trained on FARAD + MSTAR only and tested on all 100 MiniSAR (Ku band) images: how much accuracy is "
    "lost on a sensor the model never saw, and whether robust training helps there. Reference: the scene-split "
    "models, which did train on MiniSAR, on the 10 MiniSAR images they did not see."))
rows = [["model", "test images", "0.15 m", "0.25 m", "0.35 m", "future sensor"]]
L = LOSO or {}
for k, n in [("yolo26s_loso", "YOLO26s, MiniSAR unseen"), ("yolo26s_loso_robust", "YOLO26s robust, MiniSAR unseen")]:
    r = L.get(k, {})
    rows.append([n, "all 100"] + [fmt(r.get(f"AP50@{v}")) for v in (0.15, 0.25, 0.35)]
                + [fmt(r.get("rob_AP50[future_sensor]"))])
for k, n in [("yolo26s_loso", "YOLO26s, MiniSAR unseen"), ("yolo26s_loso_robust", "YOLO26s robust, MiniSAR unseen"),
             ("yolo26s_scene", "YOLO26s, MiniSAR in training"),
             ("yolo26s_scene_robust", "YOLO26s robust, MiniSAR in training")]:
    r = L.get(k, {})
    rows.append([n, "10 held-out*"] + [fmt(r.get(f"AP50@{v}{{scene_test}}")) for v in (0.15, 0.25, 0.35)] + ["-"])
table(s, 0.6, 1.5, 8.6, rows, col_w=[3.3, 1.3, 1.0, 1.0, 1.0, 1.0], size=13, row_h=0.45)
text(s, 0.6, 4.7, 8.6, 0.4, "* the 10 MiniSAR images of the scene-split test set: same images for all four rows "
     "(indicative only)", size=11, color=MUTED)
rob25, base25 = L.get("yolo26s_loso_robust", {}).get("AP50@0.25"), L.get("yolo26s_loso", {}).get("AP50@0.25")
callout(s, 9.55, 1.5, 3.15, 3.15, fmt(rob25, 2),
        f"robust YOLO26s, 0.25 m, all 100 MiniSAR images, sensor never seen in training (baseline {fmt(base25, 2)})"
        if LOSO else "AP50 at 0.25 m on a sensor never seen in training (robust model)",
        fill="FCE7B0" if not LOSO else ICE, big_color="6B4E00" if not LOSO else NAVY)
if LOSO:
    bullets(s, 0.6, 5.15, 12.1, 1.75, [
        [("A new sensor is the biggest risk: ", {"bold": True}),
         ("on the same 10 images, 0.18-0.30 AP50 lower than models that trained on this sensor", {})],
        [("Robust training helps on real unseen data: ", {"bold": True}),
         ("+0.10 at 0.15 m, +0.14 at 0.25 m on all 100 images (no gain at 0.35 m)", {})],
        [("Fix (Results 7): ", {"bold": True}), ("20 labelled MiniSAR images close the gap; harmonising the contrast "
                                                 "alone does not", {})]], size=15)
else:
    bullets(s, 0.6, 5.15, 12.1, 1.75, [
        "Question: how much accuracy is lost on a new sensor, and does robust training help on real data too?",
        "Run: configs/colab_loso_minisar*.yaml and bench_colab_loso_minisar.yaml (split: scripts/make_loso_split.py)"],
        size=15)

# ------------------------------------------------------------------------------------ 16b example: blind test
s = new_slide("Example - blind test on MiniSAR (sensor never seen)", "results", notes=(
    "Two of the 10 MiniSAR scene-split test images, which no model trained on: a hard one (MiniSAR_66: isolated "
    "cars on a car park, 4 / 5 / 10 of 10 found) and an easy one (MiniSAR_83: rows of parked cars, 17 / 19 / 19 of "
    "20). Columns: YOLO26s trained without MiniSAR (baseline, robust) and the robust model whose training set "
    "included other MiniSAR scenes. Over all 10 images the never-seen models find 59 % and 67 % of the vehicles, "
    "the model that saw MiniSAR 84 %. 0.25 m, operating threshold 0.25."))
text(s, 0.25, 2.9, 0.75, 0.4, "hard", size=13, color=MUTED, bold=True)
text(s, 0.25, 5.4, 0.75, 0.4, "easy", size=13, color=MUTED, bold=True)
picture(s, FIG / "ex_minisar_blind.png", 0.95, 1.3, w=7.15, h=5.6,
        alt="Two MiniSAR test images; trained without MiniSAR the baseline finds 4 and 17, the robust model 5 and 19, "
            "the model that saw MiniSAR 10 and 19 vehicles")
bullets(s, 8.2, 1.45, 4.6, 3.6, [
    [("Never seen, hard scene: ", {"bold": True}), ("isolated cars on a bright car park are missed (4-5 of 10)", {})],
    [("Never seen, easy scene: ", {"bold": True}), ("rows of parked cars are found (17-19 of 20)", {})],
    [("All 10 blind images: ", {"bold": True}), ("59 % / 67 % of vehicles found (baseline / robust) vs 84 % with "
                                               "MiniSAR in training", {})],
    [("Fix: ", {"bold": True}), ("20 labelled images (next slides)", {})]], size=15)
legend_row(s, 8.3, 5.55, size=12, vertical=True)

# ------------------------------------------------------------------------------------ 17 closing the sensor gap
s = new_slide("Results 7 - closing the new-sensor gap (MiniSAR)", "results", notes=(
    "Two cheap fixes for a new sensor, tested on MiniSAR (never seen in training). Harmonisation: the MiniSAR test "
    "images are re-mapped to FARAD statistics with scripts/harmonize_testset.py - no labels, no retraining. Few "
    "labels: the robust leave-one-sensor-out model is fine-tuned for 30 epochs with k labelled MiniSAR images (one "
    "per scene) next to the full training set. All rows are scored on the same 51 MiniSAR images, none of which "
    "shares ground with a labelled image (10 scene-split test images + 41 from untouched scenes)."))
A = ADAPT or {}
SP4 = (0.15, 0.25, 0.35, 0.5)
rows = [["robust YOLO26s, MiniSAR never in training", "0.15 m", "0.25 m", "0.35 m", "0.5 m"]]
for k, n in [("yolo26s_loso_robust", "as is"), ("yolo26s_loso_robust_harm_img", "+ harmonised (per image)"),
             ("yolo26s_loso_robust_harm_ds", "+ harmonised (per dataset)"), ("yolo26s_fs5", "+ 5 labelled images"),
             ("yolo26s_fs10", "+ 10 labelled images"), ("yolo26s_fs20", "+ 20 labelled images")]:
    r = A.get(k, {})
    rows.append([n] + [fmt(r.get(f"AP50@{v}{{fair}}")) for v in SP4])
table(s, 0.6, 1.5, 7.7, rows, col_w=[3.7, 1.0, 1.0, 1.0, 1.0], size=13, row_h=0.45,
      bold_cells=best_cells(rows, range(1, 5)))
text(s, 0.6, 4.75, 7.7, 0.4, "AP50 on 51 MiniSAR images that share no ground with any labelled image", size=11,
     color=MUTED)
if ADAPT:
    cd = CategoryChartData()
    cd.categories = ["0", "5", "10", "20"]
    for v in (0.15, 0.25):
        cd.add_series(f"{v} m", [round(A[k][f"AP50@{v}{{fair}}"], 2) for k in
                                 ("yolo26s_loso_robust", "yolo26s_fs5", "yolo26s_fs10", "yolo26s_fs20")])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(8.6), Inches(1.45), Inches(4.1), Inches(3.6), cd)
    ch = style_chart(gf.chart, size=12)
    chart_title(ch, "AP50 vs labelled MiniSAR images", size=13)
    for ser, c in zip(ch.series, (TEAL, ROBUST)):
        color_series(ser, c)
        pt = ser.points[3]
        pt.data_label.has_text_frame = False
        pt.data_label.show_value = True
        pt.data_label.position = XL_LABEL_POSITION.ABOVE if c == TEAL else XL_LABEL_POSITION.BELOW
        pt.data_label.number_format, pt.data_label.number_format_is_linked = "0.00", False
        pt.data_label.font.size = Pt(12)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.4, 1.0
    ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.0", False
else:
    callout(s, 8.6, 1.5, 4.1, 3.5, "TBD", "AP50 vs number of labelled MiniSAR images (0 / 5 / 10 / 20)",
            fill="FCE7B0", big_color="6B4E00")
bullets(s, 0.6, 5.2, 12.1, 1.7, ADAPT_BULLETS if ADAPT else [
    "Harmonise: scripts/harmonize_testset.py (to FARAD statistics, no labels); few labels: "
    "scripts/make_fewshot_split.py + configs/colab_loso_minisar_fewshot.yaml",
    "Bench: configs/bench_colab_minisar_adapt.yaml (chain script in its header)"], size=15)

# ----------------------------------------------------------------------------------- 17b example: MiniSAR
s = new_slide("Example - a new sensor: never seen vs a few labels", "results", notes=(
    "MiniSAR_74: shares no ground with any labelled MiniSAR image. Robust YOLO26s trained without MiniSAR, then "
    "the same model on the harmonised image, then fine-tuned with 5 and 20 labelled MiniSAR images; 0.25 m. "
    "Typical image (8 -> 10 -> 12 of 13 found), not the best case."))
picture(s, FIG / "ex_minisar_fewshot.png", 0.6, 1.45, w=12.1, h=3.6,
        alt="One MiniSAR image: never seen 8 of 13 found, harmonised 8 of 13, 5 labelled images 10 of 13, 20 labelled images 12 of 13")
legend_row(s, 0.9, 5.2)
bullets(s, 0.6, 5.75, 12.1, 1.2, [
    [("Never seen: ", {"bold": True}), ("parked rows are found, isolated cars on a different background are missed", {})],
    [("Harmonised: ", {"bold": True}), ("darker clutter, same detections; ", {}), ("20 labelled images: ", {"bold": True}),
     ("12 of 13 found, 2 false", {})]], size=15)

# ------------------------------------------------------------------------------------------- 18 official split
s = new_slide("Results 8 - official SIVED split", "results", notes=(
    "notebooks/colab_sarvd.ipynb on a Colab L4 (about 4 h for all four engines). The official split shares ground between train and test (60 of 71 "
    "FARAD / MiniSAR test chips), so these numbers are optimistic: quote them only next to published SIVED results. "
    "The {clean} column removes the overlapping test chips (few remain)."))
rows = [["model", "0.15 m", "0.25 m", "0.35 m", "0.25 m, non-overlapping", "0.25 m, ghosts"]]
for k, n in [("yolo26s", "YOLO26s-OBB"), ("rcn_r18", "RotCenterNet-R18"), ("rtmdet_r_s_ft", "RTMDet-s DOTA fine-tune"),
             ("cfar", "CA-CFAR")]:
    r = (OFF or {}).get(k, {})
    rows.append([n, fmt(r.get("AP50@0.15")), fmt(r.get("AP50@0.25")), fmt(r.get("AP50@0.35")),
                 fmt(r.get("AP50@0.25{clean}")), fmt(r.get("rob_AP50[ambiguity]"))])
table(s, 0.6, 1.55, 12.1, rows, col_w=[3.4, 1.4, 1.4, 1.4, 2.6, 1.9], size=15, row_h=0.6,
      bold_cells=best_cells(rows, range(1, 6)))
callout(s, 0.6, 4.95, 5.8, 1.85, "optimistic", "official split leaks: 60 of 71 FARAD / MiniSAR test chips overlap "
        "training ground - use only to compare with literature", big_size=30)
callout(s, 6.9, 4.95, 5.8, 1.85, "YOLO leads", "at 0.25-0.35 m, as on the scene split; RTMDet-ft edges it at 0.15 m "
        "(0.992 vs 0.983); CFAR is far behind (0.35)",
        big_size=30)

# ------------------------------------------------------------------------------------------- 18 harmonise
s = new_slide("Harmonising new data before evaluation", "new data", notes=(
    "harmonize_sar.py measures SIVED and your data and converts your data to look like the training data, without "
    "labels. Umbra check: spacing, sidelobe detection, contrast and texture all passed; the label-free vehicle size "
    "check (9.3 m median vs 5.3 m for SIVED cars) is still open - most likely the detector's boxes on this scene "
    "type, to be confirmed by looking at them. Image data: Umbra Open Data Program, CC BY 4.0."))
steps = [("Spacing", "true ground spacing; SICD slant → ground with --ground"),
         ("Sidelobes", "complex data: detect un-weighted processing, apply a Taylor window"),
         ("dB + contrast", "anchored dB window fitted to SIVED grey-level quantiles"),
         ("Target spacing", "training spacing where speckle and texture match SIVED"),
         ("Report", "contrast, speckle, texture, vehicle size vs SIVED: GOOD / BAD")]
for i, (h, d) in enumerate(steps):
    y = 1.5 + i * 1.07
    circle_num(s, 0.6, y + 0.1, i + 1)
    text(s, 1.2, y, 5.2, 0.4, h, size=16, bold=True, color=NAVY)
    text(s, 1.2, y + 0.38, 5.2, 0.6, d, size=13)
picture(s, FIG / "umbra_harmonize_report.png", 6.7, 1.45, w=6.0, h=4.45,
        alt="harmonize report for an Umbra SICD: histogram, Q-Q plot, speckle autocorrelation and previews vs SIVED")
text(s, 6.7, 5.95, 6.0, 0.95, [[("Umbra spotlight SICD: ", {"bold": True}),
                                ("slant 0.154 → 0.226 m ground; un-weighted processing found, Taylor applied; contrast "
                                 "error 3.7 grey levels; recommended 0.15 m. Open: vehicle size 9.3 m vs 5.3 m.", {})],
                               [("Image data: Umbra Open Data Program, CC BY 4.0", {"size": 10, "color": MUTED})]],
     size=12)

# ------------------------------------------------------------------------------------------- 19 integrate
s = new_slide("How to integrate new data for evaluation", "new data", notes=(
    "Run harmonize on a representative batch of at least 10 scenes, read the report and fix every BAD verdict "
    "(spacing first), then detect and evaluate at the recommended target spacing. Labels in DOTA txt format; even "
    "20-50 vehicles give a useful check. Tune on some labelled images and report on others."))
cmds = [("Harmonise a batch (≥ 10 scenes)",
         "python scripts/harmonize_sar.py harmonize my_scenes/ --out my_scenes_h --ground --sived data/raw/SIVED"),
        ("Read the report, fix every BAD", "my_scenes_h/harmonize_report.{json,png}: spacing first, then contrast, then texture"),
        ("Detect at the recommended spacing",
         "sarvd predict -w best.pt my_scenes_h/images --target-spacing 0.15 --out runs/predict_my_scenes"),
        ("Evaluate with labels (DOTA txt)",
         "sarvd eval -w best.pt --images my_scenes_h/images --labels my_labels/ --target-spacing 0.15 0.25 0.35"),
        ("Cost of remaining artifacts",
         "sarvd robustness -w best.pt --images my_scenes_h/images --labels my_labels/ --target-spacing 0.15")]
for i, (h, c) in enumerate(cmds):
    y = 1.45 + i * 0.93
    circle_num(s, 0.6, y + 0.12, i + 1)
    text(s, 1.2, y, 11.5, 0.38, h, size=16, bold=True, color=NAVY)
    box(s, 1.2, y + 0.4, 11.5, 0.42, fill="F4F7FA")
    text(s, 1.3, y + 0.42, 11.3, 0.38, c, size=12 if i != 1 else 13, font=MONO if i != 1 else FONT,
         anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.2, 12.1, 0.7, [[("Inputs: ", {"bold": True}), ("SICD / NITF / complex GeoTIFF / .npy (full treatment), "
                                                             "detected float or dB TIFF, uint8 images. ", {}),
                               ("Single images later: ", {"bold": True}), ("--params-from my_scenes_h/harmonize_report.json. ", {}),
                               ("To train on own labels: ", {"bold": True}), ("add a DOTA-layout source to the config.", {})]],
     size=13)

# ------------------------------------------------------------------------------------------- 20 recommendations
s = new_slide("Recommendations", "decision", dark=True, notes=(
    "Model choice by use case. The unseen-sensor test (MiniSAR held out) shows that a new sensor costs 0.18-0.30 AP50 "
    "(same images, vs models that saw the sensor), and 20 labelled images of the new sensor close that gap (Results 7). Still pending: "
    "Jetson speed."))
recs = [("Default for new / unseen data", "YOLO26s-OBB robust", "best under every artifact (0.87 sidelobes, 0.83 "
         "future sensor), top clean accuracy, 5.8 ms / tile. AGPL-3.0", True),
        ("Licence must be permissive", "RTMDet-s fine-tune robust", "within 0.01-0.03 AP of YOLO up to 0.3 m, "
         "Apache-2.0; ~4x slower, weak at 0.5 m", False),
        ("Own code / FM backbone / Jetson", "RotCenterNet-R18 robust", "close to RTMDet, no NMS, no third-party "
         "detector code, simplest export", False)]
for i, (use, model, why, primary) in enumerate(recs):
    x = 0.6 + i * 4.1
    box(s, x, 1.55, 3.85, 3.45, fill=TEAL if primary else STEEL)
    text(s, x + 0.25, 1.7, 3.4, 0.7, use, size=14, color="DCF5F4" if primary else "B9CADB")
    text(s, x + 0.25, 2.3, 3.4, 0.9, model, size=21, bold=True, color=WHITE)
    text(s, x + 0.25, 3.2, 3.4, 1.75, why, size=14, color=WHITE)
bullets(s, 0.6, 5.3, 12.1, 1.6, [
    [("Always harmonise first; ", {"bold": True}), ("detect at 0.15-0.25 m target spacing; avoid 0.5 m", {})],
    [("Prefer the robust variants for any new sensor: ", {"bold": True}),
     ("≤ 0.02 lower on clean data, +0.3-0.45 on simulated future-sensor data", {})],
    [("New sensor: ", {"bold": True}), ("label ~20 images (~150 vehicles), fine-tune 30 epochs (~20 min): MiniSAR 0.67 → 0.86 AP50, close to full training", {})],
], size=16, color="DCE6F0")

# ------------------------------------------------------------------------------------------- 21 caveats
s = new_slide("Caveats and next steps", "decision", notes=(
    "Known limits of the current evidence and what to run next."))
items = [("Small test set", "103 images: add bootstrap confidence intervals and AP75 / AP50:95 (box angle accuracy)"),
         ("Validation metric", "pooled over spacings, it hid RTMDet's coarse-spacing failure: judge on per-spacing test AP"),
         ("Moving vehicles", "displaced and smeared movers are not handled by any model"),
         ("Umbra size check", "9.3 m vs 5.3 m median vehicle length: inspect the boxes"),
         ("Speed", "Colab L4 numbers: benchmark on the target Jetson (docs/jetson.md)"),
         ("Next GPU runs", "few-shot with other image selections and engines; cap harmonisation's spacing pick at 0.35 m")]
for i, (h, d) in enumerate(items):
    cx, cy = 0.6 + (i % 2) * 6.15, 1.55 + (i // 2) * 1.75
    box(s, cx, cy, 5.95, 1.5, fill=ICE)
    text(s, cx + 0.25, cy + 0.15, 5.5, 0.45, h, size=17, bold=True, color=NAVY)
    text(s, cx + 0.25, cy + 0.6, 5.5, 0.85, d, size=14)

# ------------------------------------------------------------------------------------------- 22 appendix
s = new_slide("Appendix - repository map", "appendix", notes="Where things live in the repository.")
text(s, 0.6, 1.5, 12.1, 4.8, [
    "configs/    default.yaml (all settings), artifacts.yaml (scenarios), colab*.yaml, bench*.yaml,",
    "            splits/ (overlap report, scene split, leave-one-sensor-out), harmonize/ (SIVED reference)",
    "src/sarvd/  io, tiling, geometry (rotated IoU / NMS), prepare, train, augment, predict, evaluate,",
    "            robustness, artifacts, convert, harmonize, bench, cli, datasets/{sived,dota},",
    "            engines/{ultralytics,native,mmrotate,cfar}, models/{fm_backbone,examples}",
    "scripts/    harmonize_sar.py, sived_leak_check.py, sived_split_verify.py, make_loso_split.py",
    "notebooks/  colab_sarvd (official split), colab_sarvd_scene, colab_sarvd_scene_robust",
    "docs/       datasets, conversion, training, artifacts, new_data, frameworks, jetson",
    "slides/     this deck (build_pptx.py), data/ (benchmark summaries), figures/"], size=14, font=MONO)
text(s, 0.6, 6.4, 12.1, 0.5, "SIVED: Lin X. et al., Remote Sensing 15(11):2825, 2023. Umbra imagery: Umbra Open Data "
     "Program, CC BY 4.0.", size=12, color=MUTED)

prs.core_properties.title = "Oriented vehicle detection in SAR imagery (sarvd)"
prs.core_properties.subject = "sar-vehicle-obb overview"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides | LOSO:", bool(LOSO), "| official:", bool(OFF))
