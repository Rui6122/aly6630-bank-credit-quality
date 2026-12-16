"""Build the Group 4 final presentation (ALY 6630) as a PowerPoint deck.

Every number on the slides comes from the final report (report/source/final_body.md)
or, for the charts, directly from the CSV files in data/processed.

Usage:
    python build_deck.py <project_dir> <output.pptx> [layout_log.json]
"""
import json
import os
import sys
import uuid

import pandas as pd
from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION,
                            XL_MARKER_STYLE, XL_TICK_LABEL_POSITION, XL_TICK_MARK)
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

PROJECT, OUT = sys.argv[1], sys.argv[2]
LOG_PATH = sys.argv[3] if len(sys.argv) > 3 else None
DATA = os.path.join(PROJECT, "data", "processed")
FIG = os.path.join(PROJECT, "figures")

# ------------------------------------------------------------------ design
C = {
    "ink": "102A35",      # dark background (title / closing slides, table headers)
    "teal": "1F6F78",     # main colour
    "teal_d": "174E57",
    "teal_m": "5E9AA1",
    "tint": "E4EFF0",     # card background
    "mist": "F2F6F7",
    "amber": "D9822B",    # highlight: the number to remember
    "amber_l": "FBEEDD",
    "text": "1B2A30",
    "muted": "5E6E73",
    "grid": "D5DDE0",
    "bar": "A9B8BC",      # "other" bars in charts
    "bar_d": "6F8186",
    "white": "FFFFFF",
    "on_dark": "CFE3E6",
    "on_dark_m": "8FB8BE",
}
HEAD, BODY = "Cambria", "Calibri"
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 13.333, 7.5
LM, CW = 0.6, 12.133          # left margin, content width
LOG, CUR = [], {"n": 0}


def I(v):
    return int(Inches(v))


def rgb(h):
    return RGBColor.from_string(h)


# ------------------------------------------------------------------ primitives
def set_bullet(para, indent, color):
    pPr = para._p.get_or_add_pPr()
    pPr.set("marL", str(I(indent)))
    pPr.set("indent", str(-I(indent)))
    clr = etree.SubElement(etree.SubElement(pPr, qn("a:buClr")), qn("a:srgbClr"))
    clr.set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def text(s, x, y, w, h, paras, size=16, color=None, bold=False, italic=False, font=BODY,
         align="l", anchor="t", m=(0.04, 0.02, 0.04, 0.02), space_after=0, line=None,
         name=None):
    color = color or C["text"]
    tb = s.shapes.add_textbox(I(x), I(y), I(w), I(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = [I(v) for v in m]
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if not isinstance(paras, list) or (paras and isinstance(paras[0], tuple)):
        paras = [paras]
    rec = []
    for i, p in enumerate(paras):
        if isinstance(p, str):
            p = {"runs": [(p, {})]}
        elif isinstance(p, tuple):
            p = {"runs": [p]}
        elif isinstance(p, list):
            p = {"runs": p}
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[p.get("align", align)]
        ln = p.get("line", line)
        if ln:
            para.line_spacing = ln
        sb = p.get("space_before", 0)
        if sb:
            para.space_before = Pt(sb)
        sa = p.get("space_after", space_after)
        if sa:
            para.space_after = Pt(sa)
        runs = []
        for t, o in p["runs"]:
            r = para.add_run()
            r.text = t
            f = r.font
            sz = o.get("size", p.get("size", size))
            b = o.get("bold", p.get("bold", bold))
            it = o.get("italic", p.get("italic", italic))
            fn = o.get("font", p.get("font", font))
            f.size, f.bold, f.italic, f.name = Pt(sz), b, it, fn
            f.color.rgb = rgb(o.get("color", p.get("color", color)))
            runs.append([t, sz, b, it, fn])
        ind = 0
        if p.get("bullet"):
            ind = p.get("indent", 0.22)
            set_bullet(para, ind, p.get("bullet_color", C["teal"]))
        rec.append({"runs": runs, "indent": ind, "sa": sa, "sb": sb, "line": ln})
    LOG.append(dict(slide=CUR["n"], kind="text", name=tb.name, x=x, y=y, w=w, h=h,
                    m=list(m), paras=rec, anchor=anchor))
    return tb


def box(s, x, y, w, h, fill, line=None, shape="rrect", r=0.12, name=None, lw=1.0):
    st = {"rrect": MSO_SHAPE.ROUNDED_RECTANGLE, "rect": MSO_SHAPE.RECTANGLE,
          "oval": MSO_SHAPE.OVAL, "chevron": MSO_SHAPE.CHEVRON,
          "rarrow": MSO_SHAPE.RIGHT_ARROW, "tri": MSO_SHAPE.ISOSCELES_TRIANGLE}[shape]
    sh = s.shapes.add_shape(st, I(x), I(y), I(w), I(h))
    if shape == "rrect":
        sh.adjustments[0] = min(0.5, r / min(w, h))
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    if sh.has_text_frame:
        sh.text_frame.text = ""
    if name:
        sh.name = name
    LOG.append(dict(slide=CUR["n"], kind="shape", name=sh.name, x=x, y=y, w=w, h=h))
    return sh


def badge(s, x, y, d, label, fill=None, color=None, size=16):
    box(s, x, y, d, d, fill or C["teal"], shape="oval")
    text(s, x, y, d, d, label, size=size, bold=True, color=color or C["white"], align="c",
         anchor="m", m=(0, 0, 0, 0))


def hline(s, x1, y1, x2, y2, color, width=1.5, dash=False):
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    ln.line.color.rgb = rgb(color)
    ln.line.width = Pt(width)
    if dash:
        ln.line.dash_style = 4  # dash
    return ln


def new_slide(prs, dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    CUR["n"] += 1
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(C["ink"] if dark else C["white"])
    return s


def title(s, t, kicker=None):
    text(s, LM, 0.38, CW, 0.78, t, size=36, bold=True, font=HEAD, color=C["ink"],
         m=(0, 0, 0, 0), anchor="t", name="Title")
    if kicker:
        text(s, LM, 1.08, CW, 0.42, kicker, size=18, color=C["muted"], m=(0, 0, 0, 0),
             name="Kicker")


def footer(s, n=None, backup=False):
    n = CUR["n"]          # numbered automatically, so slides can be added or moved
    text(s, LM, 7.05, 6, 0.3, "ALY 6630 · Group 4 · Final project" + ("  ·  Backup" if backup else ""),
         size=10, color=C["muted"], m=(0, 0, 0, 0), name="Footer")
    text(s, W - LM - 1, 7.05, 1, 0.3, str(n), size=10, color=C["muted"], align="r",
         m=(0, 0, 0, 0), name="Slide number")


def pic(s, name, x, y, w=None, h=None, folder=None):
    """Insert a PNG keeping its aspect ratio; give w or h."""
    path = os.path.join(folder or FIG, name)
    iw, ih = Image.open(path).size
    w = h * iw / ih if w is None else w
    h = w * ih / iw if h is None else h
    s.shapes.add_picture(path, I(x), I(y), width=I(w), height=I(h))
    LOG.append(dict(slide=CUR["n"], kind="image", name=name, x=x, y=y, w=w, h=h))
    return w, h


def stat_card(s, x, y, w, h, big, label, fill=None, big_color=None, big_size=26, label_size=14):
    box(s, x, y, w, h, fill or C["tint"], r=0.12)
    text(s, x + 0.22, y + 0.08, w - 0.44, 0.5, big, size=big_size, bold=True, font=HEAD,
         color=big_color or C["teal"], anchor="m", m=(0, 0, 0, 0))
    text(s, x + 0.22, y + 0.6, w - 0.44, h - 0.66, label, size=label_size, color=C["text"], m=(0, 0, 0, 0))


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t.strip()


def caption(s, x, y, w, t, size=14):
    text(s, x, y, w, 0.34, t, size=size, bold=True, color=C["text"], m=(0, 0, 0, 0))


def source(s, t, y=6.72):
    text(s, LM, y, CW, 0.3, t, size=10, color=C["muted"], m=(0, 0, 0, 0), name="Source")


# ------------------------------------------------------------------ charts
def style_chart(ch):
    ch.font.name = BODY
    ch.font.size = Pt(12)
    ch.font.color.rgb = rgb(C["muted"])
    ch.has_title = False


def tick_skip(axis, n):
    el = axis._element
    for tag in ("c:tickLblSkip", "c:tickMarkSkip"):
        old = el.find(qn(tag))
        if old is not None:
            el.remove(old)
    anchor = el.find(qn("c:noMultiLvlLbl"))
    for tag in ("c:tickLblSkip", "c:tickMarkSkip"):
        e = etree.Element(qn(tag))
        e.set("val", str(n))
        if anchor is not None:
            anchor.addprevious(e)
        else:
            el.append(e)


def bar_chart(s, x, y, w, h, cats, vals, colors, label_fmt, horizontal=True, gap=45,
              vmin=None, vmax=None, label_low=False, name=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("Value", vals)
    t = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = s.shapes.add_chart(t, I(x), I(y), I(w), I(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch)
    ch.has_legend = False
    pl = ch.plots[0]
    pl.gap_width = gap
    pl.vary_by_categories = False
    ser = pl.series[0]
    ser.invert_if_negative = False
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(max(set(colors), key=colors.count))
    for i, col in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(col)
        pt.format.line.fill.background()
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = label_fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(12)
    dl.font.bold = True
    dl.font.color.rgb = rgb(C["text"])
    va = ch.value_axis
    va.has_major_gridlines = False
    va.visible = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ca = ch.category_axis
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.format.line.color.rgb = rgb(C["bar_d"])
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = rgb(C["text"])
    if label_low:
        ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    LOG.append(dict(slide=CUR["n"], kind="chart", name=gf.name, x=x, y=y, w=w, h=h))
    return ch


def line_chart(s, x, y, w, h, cats, series, vmin=None, vmax=None, major=None, fmt="0.0",
               skip=4, name=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, v, _, _ in series:
        cd.add_series(nm, v)
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, I(x), I(y), I(w), I(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    ch.legend.font.color.rgb = rgb(C["text"])
    for ser, (_, _, col, wd) in zip(ch.plots[0].series, series):
        ser.smooth = False
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(wd)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 5
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(C["grid"])
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.font.size = Pt(12)
    va.tick_labels.font.color.rgb = rgb(C["muted"])
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    if major:
        va.major_unit = major
    ca = ch.category_axis
    ca.major_tick_mark = XL_TICK_MARK.OUTSIDE
    ca.format.line.color.rgb = rgb(C["bar_d"])
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = rgb(C["muted"])
    tick_skip(ca, skip)
    LOG.append(dict(slide=CUR["n"], kind="chart", name=gf.name, x=x, y=y, w=w, h=h))
    return ch


def table(s, x, y, col_w, header, rows, size=14, row_h=0.44, bold=(), first_left=True):
    nr, nc = len(rows) + 1, len(header)
    gf = s.shapes.add_table(nr, nc, I(x), I(y), I(sum(col_w)), I(row_h * nr))
    tbl = gf.table
    tbl.first_row = True
    tbl.horz_banding = False
    tbl.vert_banding = False
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = I(cw)
    for i in range(nr):
        tbl.rows[i].height = I(row_h)
    for i, r in enumerate([header] + rows):
        for j, v in enumerate(r):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(C["ink"] if i == 0 else (C["mist"] if i % 2 == 0 else C["white"]))
            cell.margin_left = cell.margin_right = I(0.08)
            cell.margin_top = cell.margin_bottom = I(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if (j == 0 and first_left) else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(v)
            f = run.font
            f.size = Pt(size if i else size - 1)
            f.name = BODY
            f.bold = (i == 0) or ((i, j) in bold)
            f.color.rgb = rgb(C["white"] if i == 0 else C["text"])
            LOG.append(dict(slide=CUR["n"], kind="text", name=f"cell{i},{j}",
                            x=x + sum(col_w[:j]), y=y + i * row_h, w=col_w[j], h=row_h,
                            m=[0.08, 0.03, 0.08, 0.03], anchor="m",
                            paras=[{"runs": [[str(v), size if i else size - 1, f.bold, False, BODY]],
                                    "indent": 0, "sa": 0, "sb": 0, "line": None}]))
    return tbl


def add_sections(prs, sections):
    pres = prs.part._element
    ids = [e.get("id") for e in pres.sldIdLst]
    p14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    ext_lst = pres.find(qn("p:extLst"))
    if ext_lst is None:
        ext_lst = etree.SubElement(pres, qn("p:extLst"))
    ext = etree.SubElement(ext_lst, qn("p:ext"))
    ext.set("uri", "{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
    lst = etree.SubElement(ext, "{%s}sectionLst" % p14, nsmap={"p14": p14})
    for nm, idx in sections:
        sec = etree.SubElement(lst, "{%s}section" % p14)
        sec.set("name", nm)
        sec.set("id", "{%s}" % str(uuid.uuid4()).upper())
        sl = etree.SubElement(sec, "{%s}sldIdLst" % p14)
        for i in idx:
            etree.SubElement(sl, "{%s}sldId" % p14).set("id", ids[i])


# ------------------------------------------------------------------ data
models = pd.read_csv(os.path.join(DATA, "model_comparison_overall.csv"))
test = models[models.stage == "test"].set_index("model")
pers_mae = test.loc["Persistence", "MAE"]
rank = pd.read_csv(os.path.join(DATA, "ranking_summary.csv"))
rank_t = rank[rank.stage == "test"].set_index("score")
sector = pd.read_csv(os.path.join(DATA, "sector_ratio_by_group.csv"))
sector_p = sector.pivot(index="quarter", columns="group", values="sector_ratio")
textq = pd.read_csv(os.path.join(DATA, "text_quarterly_all.csv")).set_index("release_q")
outl = pd.read_csv(os.path.join(DATA, "outliers_multivariate_2026Q2.csv"))
errg = pd.read_csv(os.path.join(DATA, "errors_by_change_group.csv"))
qoos = pd.read_csv(os.path.join(DATA, "text_vs_macro_quarter_oos.csv"))


def qlabel(q):          # "2021Q1" -> "2021 Q1"
    return q[:4] + " " + q[4:]


# ------------------------------------------------------------------ deck
prs = Presentation()
prs.slide_width, prs.slide_height = I(W), I(H)
prs.core_properties.title = "Can Analysts Tell Which Banks to Watch? (ALY 6630 Group 4)"
prs.core_properties.author = "ALY 6630 Group 4"

# ===== 1. Title ======================================================
s = new_slide(prs, dark=True)
text(s, LM, 0.6, 8, 0.4, "ALY 6630 · Final Project · Group 4", size=16,
     color=C["on_dark_m"], m=(0, 0, 0, 0))
text(s, LM, 1.75, 8.5, 1.75, "Can Analysts Tell Which Banks to Watch?", size=44, bold=True,
     font=HEAD, color=C["white"], m=(0, 0, 0, 0), line=0.95)
text(s, LM, 3.65, 8.3, 0.95, "Bank financial health, FOMC minutes, and next-quarter credit asset quality",
     size=22, color=C["on_dark"], m=(0, 0, 0, 0))
text(s, LM, 5.25, 8.5, 0.4, "Shiyue Qiu  ·  Minh Tung Nguyen  ·  Mehak Agrawal  ·  Rui Zhang",
     size=18, bold=True, color=C["white"], m=(0, 0, 0, 0))
text(s, LM, 5.72, 8.5, 0.4, "Northeastern University  ·  Instructor: Edwin, Vivian Clements  ·  December 17, 2026",
     size=14, color=C["on_dark_m"], m=(0, 0, 0, 0))
# watch-list motif: ranked bars, one flagged
bars = [3.0, 2.7, 2.45, 2.2, 1.95, 1.7, 1.45]
for i, bw in enumerate(bars):
    yy = 1.55 + i * 0.6
    flagged = i == 2
    box(s, 9.55, yy + 0.08, 0.26, 0.26, C["amber"] if flagged else C["teal_m"], shape="oval")
    box(s, 10.0, yy, bw, 0.42, C["amber"] if flagged else C["teal"], r=0.1)
notes(s, """
[Part 1 · about 20 seconds]
Good afternoon. We are Group 4: Shiyue, Minh Tung, Mehak, and Rui.
Our project asks a practical question: can credit-risk analysts tell, one quarter ahead, which banks to watch?
We used public bank data from the FDIC, the minutes of the Federal Reserve's FOMC meetings, and five macroeconomic series.
We will present in four parts and take questions at the end.
""")

# ===== 2. Bottom line ================================================
s = new_slide(prs)
title(s, "The bottom line in three numbers")
cards = [
    ("RQ1 · Forecasting", [("1.2%", {})],
     "Best model’s gain over persistence",
     "Only absolute-error boosting beat “no change” (95% interval 0.7%–1.7%); "
     "it won 15 of 18 backtest quarters."),
    ("RQ1 · Ranking", [("27%", {}), ("  vs 8.2%", {"size": 28, "color": C["muted"]})],
     "Top-100 hit rate vs a random list",
     "A classifier for “rise of 0.5 pp or more” did best, but sorting by the current "
     "ratio already reached 24%."),
    ("RQ2 & RQ3 · FOMC text", [("1 of 40", {})],
     "Text tests significant after controls",
     "The minutes track the cycle, but add no reliable information beyond the sector trend "
     "and macro data, for sectors or single banks."),
]
cw, gap = 3.85, 0.29
for i, (chip, big, lab, body) in enumerate(cards):
    x = LM + i * (cw + gap)
    box(s, x, 1.55, cw, 4.4, C["tint"], r=0.15)
    box(s, x + 0.3, 1.85, 2.6, 0.4, C["white"], r=0.2)
    text(s, x + 0.3, 1.85, 2.6, 0.4, chip, size=14, bold=True, color=C["teal"], anchor="m",
         align="c", m=(0.05, 0, 0.05, 0))
    text(s, x + 0.3, 2.45, cw - 0.6, 1.05, [{"runs": big}], size=54, bold=True, font=HEAD,
         color=C["amber"] if i == 1 else C["teal"], m=(0, 0, 0, 0), anchor="m")
    text(s, x + 0.3, 3.6, cw - 0.6, 0.62, lab, size=18, bold=True, color=C["text"], m=(0, 0, 0, 0))
    text(s, x + 0.3, 4.3, cw - 0.6, 1.55, body, size=16, color=C["muted"], m=(0, 0, 0, 0))
box(s, LM, 6.15, CW, 0.72, C["ink"], r=0.12)
text(s, LM + 0.3, 6.15, CW - 0.6, 0.72,
     [("Takeaway: ", {"bold": True, "color": C["amber"]}),
      ("keep persistence as the benchmark, rank banks with a model built for ranking, and read the minutes as context.", {"color": C["white"]})],
     size=16, anchor="m", m=(0, 0, 0, 0))
footer(s, 2)
notes(s, """
[Part 1 · about 1 minute]
Here is our answer in three numbers.
1.2%: our best model improved on the simplest forecast, "next quarter equals this quarter", which we call persistence, by only 1.2%. Every model trained on squared error lost to persistence. When we replayed the method over 18 quarters back to 2022, it won in 15 of them, by about 2% on average: small but steady.
27% vs 8.2%: if we rank banks with a classifier and take the top 100, 27% really deteriorate; a random list gives 8.2%. But simply sorting by the current ratio already gives 24%.
1 of 40: after controlling for the sector trend and two macro indicators, only 1 of 40 tests of the FOMC text was significant, about what chance alone would give.
So: keep persistence as the benchmark, use a ranking model for watchlists, and read the minutes as context.
If asked "Is 1.2% useful?": it is real (95% interval 0.7% to 1.7%, better in 6 of 7 quarters) but small in practice. The bigger lesson is about matching the loss to the measure.
""")

# ===== 3. The question ==============================================
s = new_slide(prs)
title(s, "The question analysts face every quarter")
box(s, LM, 1.55, 5.6, 4.85, C["tint"], r=0.15)
text(s, LM + 0.35, 1.8, 5.0, 0.4, "What we forecast", size=18, bold=True, color=C["teal"], m=(0, 0, 0, 0))
text(s, LM + 0.35, 2.3, 5.0, 1.05,
     [[("Noncurrent loan ratio", {"bold": True})],
      [("= noncurrent loans ÷ total loans", {})]],
     size=24, font=HEAD, color=C["text"], m=(0, 0, 0, 0))
text(s, LM + 0.35, 3.5, 5.0, 1.0,
     "Noncurrent = at least 90 days past due, or no longer accruing interest.",
     size=16, color=C["text"], m=(0, 0, 0, 0))
box(s, LM + 0.35, 4.35, 4.9, 0.8, C["white"], r=0.12)
text(s, LM + 0.5, 4.35, 4.65, 0.8,
     [("Example: ", {"bold": True}), ("$0.5M noncurrent on $100M of loans = 0.5%", {})],
     size=15, anchor="m", m=(0, 0, 0, 0))
text(s, LM + 0.35, 5.35, 5.0, 0.95,
     [("Audience: ", {"bold": True, "color": C["teal"]}),
      ("credit-risk analysts at supervisors, lenders, and investors who build a watchlist each quarter.", {})],
     size=15, m=(0, 0, 0, 0))
rqs = [
    ("RQ1", "Can a bank’s own financial data beat “no change” (persistence), and flag banks whose ratio will jump?"),
    ("RQ2", "Does FOMC language on uncertainty, weakening, and credit add anything beyond the sector trend and macro data?"),
    ("RQ3", "Does adding FOMC text to bank-level models improve forecasts or the ranking of banks?"),
]
for i, (tag, q) in enumerate(rqs):
    yy = 1.55 + i * 1.66
    box(s, 6.55, yy, 6.18, 1.45, C["mist"], r=0.15)
    badge(s, 6.8, yy + 0.4, 0.66, str(i + 1), size=20)
    text(s, 7.7, yy + 0.12, 4.85, 0.36, tag, size=14, bold=True, color=C["teal"], m=(0, 0, 0, 0))
    text(s, 7.7, yy + 0.45, 4.85, 0.95, q, size=15, color=C["text"], m=(0, 0, 0, 0))
footer(s, 3)
notes(s, """
[Part 1 · about 1 minute]
Our audience is credit-risk analysts at supervisors, lenders, and investors. Each quarter they must choose which banks to review more closely.
The number they check first is the noncurrent loan ratio: loans that are at least 90 days past due or no longer paying interest, divided by total loans. Example: 0.5 million dollars of noncurrent loans on 100 million of loans is 0.5%.
Three research questions:
RQ1: can a bank's own financial data beat persistence, and can it flag banks whose ratio will jump?
RQ2: does FOMC language about uncertainty, weakening, and credit add information beyond the sector trend and macro data?
RQ3: does adding the text to bank-level models help?
What is new compared with earlier work: we judge every model against the free "no change" forecast, we evaluate for the real decision (a limited watchlist, precision at K), and we test the Fed text at the level where it varies, 22 quarters, instead of treating 100,000 bank records as independent evidence.
If asked "Why this ratio?": every FDIC-insured bank reports it every quarter, so it is comparable across thousands of banks.
""")

# ===== 4. Data =======================================================
s = new_slide(prs)
title(s, "Data: three public sources, 2021–2026")
srcs = [
    ("FDIC bank data", "107,268", "bank-quarter records",
     ["23 report dates, 2021 Q1–2026 Q3", "BankFind Suite API, 21 fields kept",
      "Target recomputed from its two parts: matched"]),
    ("FOMC minutes", "44", "minutes, Jan 2021–Jun 2026",
     ["Outlook section only: 94,786 words, 3,223 sentences", "Grouped by release quarter: 22 text observations",
      "Only 15 of them in the training period"]),
    ("FRED macro series", "5", "economic indicators",
     ["Unemployment rate, real GDP, fed funds rate", "10y–2y and Baa–10y spreads",
      "Quarterly averages, plus changes"]),
]
cw, gap = 3.85, 0.29
for i, (hd, big, sub, pts) in enumerate(srcs):
    x = LM + i * (cw + gap)
    box(s, x, 1.55, cw, 4.85, C["tint"], r=0.15)
    text(s, x + 0.3, 1.8, cw - 0.6, 0.4, hd, size=18, bold=True, color=C["teal"], m=(0, 0, 0, 0))
    text(s, x + 0.3, 2.25, cw - 0.6, 0.95, big, size=54, bold=True, font=HEAD, color=C["ink"],
         m=(0, 0, 0, 0), anchor="m")
    text(s, x + 0.3, 3.2, cw - 0.6, 0.4, sub, size=16, color=C["muted"], m=(0, 0, 0, 0))
    text(s, x + 0.3, 3.85, cw - 0.6, 2.4,
         [{"runs": [(p, {})], "bullet": True, "space_after": 8} for p in pts],
         size=16, color=C["text"], m=(0, 0, 0, 0))
source(s, "Downloaded December 5, 2026 (FDIC, FOMC) and December 11, 2026 (FRED). Download functions: bank_text_tools.py, imported by our notebook.")
footer(s, 4)
notes(s, """
[Part 1 · about 1 minute]
We combined three public sources.
FDIC: all banks for 23 report dates, 2021 Q1 to 2026 Q3, from the BankFind Suite API: 107,268 bank-quarter records and 21 fields. We recomputed the target from its two parts and it matched.
FOMC minutes: all 44 minutes from January 2021 to June 2026. We used only the section on participants' views of the economy, about 95,000 words. Grouped by release quarter, that is only 22 text observations, 15 in the training period.
FRED: five series: unemployment, real GDP, the fed funds rate, and two interest-rate spreads, averaged by quarter.
Our download functions are in bank_text_tools.py, which our notebook imports (course requirement: at least two functions in a .py file).
If asked "Why start in 2021?": that was the period in our proposal. It covers about one post-pandemic credit cycle, which is also a limitation.
""")

# ===== 5. Timing and split ==========================================
s = new_slide(prs)
title(s, "Prediction point and time-based split")
caption(s, LM, 1.5, 8, "Timeline for one forecast")
ty = 2.55
hline(s, LM + 0.2, ty, LM + CW - 0.2, ty, C["bar"], width=3)
steps = [
    (0.85, "Quarter t ends", "Day 0", C["teal"]),
    (3.85, "Call Reports due", "Day 30 (35 for some banks)", C["teal"]),
    (6.85, "Prediction point", "Day 60: forecast is made", C["amber"]),
    (9.85, "Quarter t+1 ends", "The target date", C["teal"]),
]
for xx, hd, sub, col in steps:
    box(s, xx + 0.95, ty - 0.17, 0.34, 0.34, col, shape="oval")
    text(s, xx, ty + 0.3, 2.25, 0.36, hd, size=16, bold=True, color=col if col == C["amber"] else C["text"],
         align="c", m=(0, 0, 0, 0))
    text(s, xx, ty + 0.66, 2.25, 0.36, sub, size=14, color=C["muted"], align="c", m=(0, 0, 0, 0))
text(s, LM, 3.75, CW, 0.4,
     [("Features use only quarter t data and minutes released during quarter t  →  ", {}),
      ("about 2–3 months of lead time", {"bold": True, "color": C["teal"]})],
     size=16, m=(0, 0, 0, 0))
caption(s, LM, 4.45, 8, "Forecasting pairs, split by time (never at random)")
segs = [("Train", 69984, "Outcomes 2021 Q2–2024 Q4", C["teal"]),
        ("Validation", 17514, "2025: choose settings", C["teal_m"]),
        ("Test", 12664, "2026 Q1–Q3: used once", C["amber"])]
tot = sum(v for _, v, _, _ in segs)
xx = LM
for nm, v, sub, col in segs:
    ww = CW * v / tot
    box(s, xx, 4.9, ww - 0.04, 0.72, col, shape="rect")
    text(s, xx, 4.9, ww - 0.04, 0.72, [[(nm, {"bold": True}), ("  %s" % f"{v:,}", {})]], size=15,
         color=C["white"], anchor="m", align="c", m=(0.03, 0, 0.03, 0))
    text(s, xx, 5.7, ww - 0.04, 0.62, sub, size=14, color=C["muted"], align="c", m=(0, 0, 0, 0))
    xx += ww
source(s, "Uncertainty: 2,000 resamples of banks for 95% intervals. Call Report deadline: FDIC FIL-10-2026.")
footer(s, 5)
notes(s, """
[Part 1 · about 1 minute]
A forecast is only fair if it uses data that existed at that time.
Banks must file their Call Report within 30 days after the quarter ends, or 35 days for banks with more than one foreign office. So we make the forecast 60 days after the quarter ends. Text features use only minutes released during that quarter.
The target is the ratio at the end of the next quarter, so an analyst gets about two to three months of lead time.
We split by time, never at random: train on outcomes from 2021 Q2 to 2024 Q4 (69,984 pairs), choose settings on 2025 (17,514), and test once on 2026 Q1 to Q3 (12,664). For uncertainty, we resampled banks 2,000 times.
If asked "Why not random cross-validation?": a random split lets the model learn from the future, and banks in the same quarter share the same conditions.
""")

# ===== 5b. Pipeline =================================================
s = new_slide(prs)
title(s, "From raw downloads to a watchlist", "Bronze keeps the downloads; Silver cleans them; Gold holds one row per prediction")
pic(s, "fig_pipeline_medallion.png", LM, 1.6, w=CW)
source(s, "One command (code/run_pipeline.py) reruns every script in dependency order (a DAG). 28 automated tests (pytest) check the data contracts. "
          "Packages pinned in requirements.txt; work done on a Git branch.", y=6.62)
footer(s)
notes(s, """
[Part 1 · about 45 seconds]
This is how the data flow. We follow the Medallion idea from class.
Bronze: the raw downloads, kept exactly as received: the FDIC API, the 44 minutes, and the FRED files. We never edit them, so everything can be rebuilt.
Silver: cleaned and standardized tables, for example dates turned into quarters and the zero-loan ratios set to missing. The cleaned bank panel is saved as Parquet.
Gold: the modeling tables, one row per bank and quarter, with features built only from past quarters.
Outputs: the watchlist, the report, and an interactive dashboard.
The scripts form a directed acyclic graph; one command runs them in that order, and 28 automated tests check things like row counts and that no feature uses future data.
If asked "ETL or ELT?": ETL. We transform in Python before loading into the modeling tables; the raw layer is kept so we could also work ELT-style.
""")

# ===== 6. Cleaning ==================================================
s = new_slide(prs)
title(s, "Cleaning removed 2,004 artificial zeros")
steps7 = ["Select 21 of several hundred API fields", "Convert dates to quarters and a quarter index",
          "Zero-loan ratios: 0 → missing", "Build features from back-to-back quarters only",
          "Pair each bank with its next-quarter report", "Handle missing values (training statistics only)",
          "Clean FOMC text: Beautiful Soup, sentences"]
caption(s, LM, 1.5, 5.4, "Seven preparation steps")
for i, st in enumerate(steps7):
    yy = 1.95 + i * 0.66
    hot = i == 2
    box(s, LM, yy, 5.55, 0.56, C["amber_l"] if hot else C["mist"], r=0.1)
    badge(s, LM + 0.1, yy + 0.07, 0.42, str(i + 1), fill=C["amber"] if hot else C["teal"], size=14)
    text(s, LM + 0.65, yy, 4.85, 0.56, st, size=15, bold=hot, anchor="m", m=(0, 0, 0, 0))
box(s, 6.55, 1.55, 6.18, 5.05, C["tint"], r=0.15)
text(s, 6.85, 1.75, 5.6, 0.4, "The fix that mattered (step 3)", size=18, bold=True, color=C["teal"], m=(0, 0, 0, 0))
text(s, 6.85, 2.2, 5.6, 0.95,
     "When a bank reports zero loans, the API shows its ratio as 0. The ratio is undefined, and banks "
     "switching between zero and positive loans created fake jumps.",
     size=15, m=(0, 0, 0, 0))
ba = [("Share of zero ratios", "15.4%", "13.7%"),
      ("Skew of quarterly change", "−5.1", "+4.25"),
      ("ROA 99th percentile (step 5)", "9.4%", "3.7%")]
for i, (lab, b, a) in enumerate(ba):
    yy = 3.3 + i * 1.05
    box(s, 6.85, yy, 5.6, 0.9, C["white"], r=0.12)
    text(s, 7.05, yy, 2.6, 0.9, lab, size=15, bold=True, anchor="m", m=(0, 0, 0, 0))
    text(s, 9.55, yy, 1.15, 0.9, b, size=24, bold=True, font=HEAD, color=C["bar_d"], anchor="m", align="r", m=(0, 0, 0, 0))
    text(s, 10.75, yy, 0.45, 0.9, "→", size=24, color=C["muted"], anchor="m", align="c", m=(0, 0, 0, 0))
    text(s, 11.2, yy, 1.1, 0.9, a, size=24, bold=True, font=HEAD, color=C["amber"], anchor="m", align="l", m=(0, 0, 0, 0))
source(s, "Step 5 keeps pairs with positive loans in both quarters, which removes trust companies with extreme profitability (median ROA 6.8%).")
footer(s, 6)
notes(s, """
[Part 2 · about 1 minute]
We prepared the data in seven steps, shown on the left. The one that mattered most was step 3.
When a bank has zero loans, the API reports its ratio as 0, but the ratio is really undefined. That happened in 2,004 records, and banks switching between zero and positive loans created fake jumps. We set these values to missing.
This lowered the share of zero ratios from 15.4% to 13.7% and flipped the skew of the quarterly change from minus 5.1 to plus 4.25. Now the long tail is large increases, which is what we expect for credit problems.
Requiring loans in both quarters of a pair (step 5) also removed trust companies with extreme profitability, so the 99th percentile of ROA fell from 9.4% to 3.7%.
If asked about ROE: ROE is missing by definition when retained earnings are negative, so we used ROA instead.
""")

# ===== 6b. Foundational EDA =========================================
s = new_slide(prs)
title(s, "What the foundational EDA showed")
pic(s, "fig_eda_numeric_distributions.png", LM, 1.4, h=5.25)
eda = [("Skew 7.8 · ROA skew 50", "Extreme tails, so we use medians, Spearman correlation, and robust outlier rules"),
       ("Spearman 0.81 vs Pearson ≈ 0", "Asset and deposit growth: a few extreme banks hide a strong link"),
       ("85% of pairs complete", "Gaps come from the start of the data window, not from bank condition"),
       ("Cramér’s V ≤ 0.07", "Size, loan type, and charter are only weakly linked to a sharp rise")]
for i, (big, lab) in enumerate(eda):
    stat_card(s, 7.05, 1.45 + i * 1.32, 5.68, 1.2, big, lab, big_size=22,
              fill=C["amber_l"] if i == 0 else C["tint"], big_color=C["amber"] if i == 0 else C["teal"])
footer(s)
notes(s, """
[Part 2 · about 1 minute]
Before modeling we did a full exploratory analysis of every variable. The left side shows the distribution of every numerical feature.
Four findings shaped our choices.
One: the data are very skewed. The target has skewness 7.8, and ROA about 50. So we used medians, rank correlations, and robust outlier rules, not means and z-scores.
Two: Pearson and Spearman can disagree. Asset growth and deposit growth have a Spearman correlation of 0.81 but a Pearson correlation near zero, because a few extreme banks dominate Pearson.
Three: 85% of modeling pairs are complete. The gaps are almost all at the start of our data window, when the previous quarter did not exist, so they say nothing about the bank's condition.
Four: categorical variables such as size and loan specialization are only weakly associated with a sharp rise: Cramér's V at most 0.07.
Everything else is in the report's Appendix E and the dashboard.
""")

# ===== 7. Imputation ================================================
s = new_slide(prs)
title(s, "Missing volatility: KNN fills it best")
caption(s, LM, 1.45, CW, "Volatility of the ratio: observed values (grey) and values filled by three methods, training pairs")
IW = 10.0
s.shapes.add_picture(os.path.join(FIG, "fig_prep_volatility_imputation.png"), I(LM + (CW - IW) / 2), I(1.85), width=I(IW))
LOG.append(dict(slide=CUR["n"], kind="image", name="fig", x=LM + (CW - IW) / 2, y=1.85, w=IW, h=IW * 720 / 2100))
stats = [("16.4%", "of records lack volatility; 99.2% of these are in 2021 Q1\u2013Q3"),
         ("0.086", "KNN error on hidden values (median 0.182, iterative 0.155)"),
         ("0.2952\u20130.2965", "test MAE across all 9 choices: forecasts barely change")]
cw, gap = 3.85, 0.29
for i, (big, lab) in enumerate(stats):
    x = LM + i * (cw + gap)
    box(s, x, 5.45, cw, 1.42, C["tint"], r=0.12)
    text(s, x + 0.25, 5.53, cw - 0.5, 0.5, big, size=24, bold=True, font=HEAD,
         color=C["amber"] if i == 1 else C["teal"], anchor="m", m=(0, 0, 0, 0))
    text(s, x + 0.25, 6.05, cw - 0.5, 0.76, lab, size=14, color=C["text"], m=(0, 0, 0, 0))
footer(s, 7)
notes(s, """
[Part 2 · about 1 minute]
Volatility, the standard deviation of the ratio over the last four quarters, is missing for 16.4% of records. This is not random: 99.2% of those are in 2021 Q1 to Q3, simply because four quarters of history do not exist yet.
We compared nine ways to handle it, including KNN, iterative imputation, a peer-group median, and k-means clusters, and a missing-value indicator. To test accuracy, we hid known values using real missing-value patterns and filled them back in. KNN with 10 neighbors was best: error 0.086 points, against 0.182 for the median and 0.155 for iterative imputation. The charts show why: the median puts every bank at one value (the orange line), while KNN keeps the spread.
But for forecasting, the choice made almost no difference (test MAE 0.2952 to 0.2965), because the test data have almost no missing values. So we kept the simple methods in the final models.
If asked: iterative imputation was unreliable for growth variables; for loan growth its error was 559 points, because a linear model extrapolates far outside the data.
""")

# ===== 8. Outliers ==================================================
s = new_slide(prs)
title(s, "Outliers are real banks that move more")
order = ["Specialized business model", "Credit problems or a volatile ratio",
         "Balance sheet jumped in one quarter (merger, acquisition, or fast growth)",
         "Large loss or unusually high profit", "Unusual funding: very high capital or few deposits",
         "Combination of moderately unusual values"]
short = ["Specialized business model", "Credit problems", "Balance-sheet jump (merger)",
         "Large loss or high profit", "Unusual funding", "Mixed, moderately unusual"]
cnt = outl.reason.value_counts()
vals = [int(cnt[o]) for o in order]
caption(s, LM, 1.5, 6.9, "Why 120 banks were flagged in 2026 Q2 (number of banks)")
bar_chart(s, LM, 1.85, 6.9, 4.6, short[::-1], vals[::-1],
          [C["bar"]] * 5 + [C["teal"]], '0', gap=40, vmax=44, name="Outlier reasons")
box(s, 7.85, 1.55, 4.88, 1.6, C["tint"], r=0.15)
text(s, 8.1, 1.68, 4.4, 0.62, [[("120", {"size": 36, "font": HEAD, "color": C["teal"]}),
                                ("  of 4,224 banks", {"size": 18})]], bold=True, m=(0, 0, 0, 0), anchor="m")
text(s, 8.1, 2.35, 4.4, 0.7, "Isolation Forest 85 · LOF 85 · both 50. KNN distance and DBSCAN agree: 35 flagged by all four",
     size=14, color=C["muted"], m=(0, 0, 0, 0))
box(s, 7.85, 3.35, 4.88, 1.6, C["amber_l"], r=0.15)
text(s, 8.1, 3.48, 4.4, 0.62, [[("0.79", {"color": C["amber"]}), (" vs 0.27 pp", {"size": 24, "color": C["text"]})]],
     size=36, bold=True, font=HEAD, m=(0, 0, 0, 0), anchor="m")
text(s, 8.1, 4.15, 4.4, 0.7, "average absolute change next quarter: flagged banks vs all others",
     size=14, color=C["muted"], m=(0, 0, 0, 0))
box(s, 7.85, 5.15, 4.88, 1.3, C["mist"], r=0.15)
text(s, 8.1, 5.22, 4.4, 1.16,
     [[("Tukey 3×IQR rule ", {"bold": True}),
       ("flags 14.1% of quarterly changes: most changes are near zero, so the range is tiny. "
        "Not data errors → kept.", {})]],
     size=14, m=(0, 0, 0, 0), anchor="m")
footer(s, 8)
notes(s, """
[Part 2 · about 1 minute]
We checked outliers in two ways.
First, Tukey's rule of three interquartile ranges. It flags 2% to 5% of most features, but 14.1% of quarterly changes, because most changes are close to zero and the range is tiny. So that rule does not suit our target.
Second, for unusual combinations of features, we ran Isolation Forest and Local Outlier Factor on all 4,224 banks in 2026 Q2, flagging 2% with each. Together they flagged 120 banks, 50 by both.
We looked at why. The largest group, 36 banks, has a specialized business model, like credit-card or trust-like banks. 27 have real credit problems, and 20 grew suddenly, usually after a merger.
We also checked them with two more methods, distance to the nearest neighbors and DBSCAN: 35 banks were flagged by all four methods.
These are real banks, not data errors, so we kept them. And they matter for monitoring: next quarter their ratio moved 0.79 points on average, against 0.27 for the other banks.
""")

# ===== 9. Target ====================================================
s = new_slide(prs)
title(s, "Most banks barely move; small ones swing")
tiles = [("13.7%", "of bank-quarters have no noncurrent loans at all"),
         ("0.34% vs 0.74%", "median vs mean ratio: a long right tail"),
         ("56%", "of held-out banks changed by less than 0.1 pp in a quarter")]
for i, (big, lab) in enumerate(tiles):
    yy = 1.55 + i * 1.66
    box(s, LM, yy, 4.2, 1.45, C["amber_l"] if i == 2 else C["tint"], r=0.15)
    text(s, LM + 0.3, yy + 0.12, 3.7, 0.65, big, size=30 if i == 1 else 36, bold=True, font=HEAD,
         color=C["amber"] if i == 2 else C["teal"], m=(0, 0, 0, 0), anchor="m")
    text(s, LM + 0.3, yy + 0.78, 3.7, 0.62, lab, size=14, color=C["text"], m=(0, 0, 0, 0))
sizes = ["Under $100M", "$100M–$1B", "$1B–$10B", "$10B–$250B", "Over $250B"]
caption(s, 5.2, 1.5, 7.5, "Standard deviation of the quarterly change (pp), by bank size")
bar_chart(s, 5.2, 1.85, 7.53, 2.35, sizes, [1.02, 0.53, 0.54, 0.40, 0.13],
          [C["teal"]] + [C["bar"]] * 3 + [C["teal_d"]], '0.00', horizontal=False, gap=60, vmax=1.25,
          name="SD by size")
caption(s, 5.2, 4.3, 7.5, "Bank-quarters with no noncurrent loans (%), by bank size")
bar_chart(s, 5.2, 4.65, 7.53, 2.0, sizes, [29.6, 13.5, 3.7, 1.9, 2.6],
          [C["teal"]] + [C["bar"]] * 3 + [C["teal_d"]], '0.0"%"', horizontal=False, gap=60, vmax=36,
          name="Zero share by size")
source(s, "Bank-quarters with positive loans, 2021 Q1–2026 Q2 (100,980). Size groups follow the FDIC Quarterly Banking Profile.", y=6.75)
footer(s, 9)
notes(s, """
[Part 2 · about 1 minute]
Now the target itself. It is very skewed: 13.7% of bank-quarters have no noncurrent loans at all, the median ratio is 0.34%, and the mean is 0.74%, pulled up by a long right tail.
Most banks barely move: in the held-out quarters, 56% changed by less than 0.1 percentage point. Please remember this number; it explains our main result.
Size matters a lot. For banks under 100 million dollars, 29.6% have no noncurrent loans, and the quarterly change has a standard deviation of 1.02 points. For the largest banks it is 0.13. A small bank has few loans, so one bad loan moves its ratio a lot.
So warning thresholds should depend on bank size, and any average error is dominated by small banks.
""")

# ===== 10. Sector ===================================================
s = new_slide(prs)
title(s, "Sector credit quality split by size")
qs = list(sector_p.index)
caption(s, LM, 1.5, 8.2, "Sector noncurrent loan ratio (%), total noncurrent loans ÷ total loans")
line_chart(s, LM, 1.85, 8.2, 4.75, [qlabel(q) for q in qs],
           [("All banks", sector_p["All banks"].round(3).tolist(), C["ink"], 3.0),
            ("Under $1B", sector_p["Under $1B"].round(3).tolist(), C["teal_m"], 2.0),
            ("$1B–$10B", sector_p["$1B-$10B"].round(3).tolist(), C["amber"], 2.0),
            ("Over $10B", sector_p["Over $10B"].round(3).tolist(), C["bar_d"], 2.0)],
           vmin=0.4, vmax=1.3, major=0.2, fmt="0.0", skip=4, name="Sector ratio")
call = [("All banks", "1.14% (2021 Q1) → 0.72% (2022 Q3) → 0.98% (2024 Q4)"),
        ("Since 2025", "Under $1B: 0.67% → 0.90%\n$1B–$10B: 0.75% → 1.04%\nOver $10B: 1.04% → 0.92%"),
        ("Caution", "One bank caused about 70% of the 2026 Q3 jump in the $1B–$10B group")]
ys = [1.55, 2.95, 5.05]
hs = [1.2, 1.9, 1.35]
for (hd, body), yy, hh in zip(call, ys, hs):
    box(s, 9.1, yy, 3.63, hh, C["amber_l"] if hd == "Caution" else C["tint"], r=0.12)
    text(s, 9.3, yy + 0.1, 3.25, 0.34, hd, size=14, bold=True,
         color=C["amber"] if hd == "Caution" else C["teal"], m=(0, 0, 0, 0))
    text(s, 9.3, yy + 0.45, 3.25, hh - 0.5, [{"runs": [(ln, {})]} for ln in body.split("\n")],
         size=14, m=(0, 0, 0, 0))
footer(s, 10)
notes(s, """
[Part 2 · about 1 minute]
For the quarter-level part we computed one sector ratio per quarter: total noncurrent loans divided by total loans, for all banks and three size groups.
The all-bank ratio fell from 1.14% in 2021 Q1 to 0.72% in 2022 Q3, then rose to 0.98% by the end of 2024.
Since 2025 the groups have split. Smaller banks rose: under 1 billion from 0.67% to 0.90%, and 1 to 10 billion from 0.75% to 1.04%. The largest banks fell from 1.04% to 0.92%.
One caution: a single institution caused about 70% of the 2026 Q3 jump in the 1 to 10 billion group. Group ratios can be moved by very few banks.
This sector series is what we try to explain with the FOMC text next.
""")

# ===== 11. FOMC language ============================================
s = new_slide(prs)
title(s, "FOMC language follows the policy cycle")
tq = list(textq.index)
caption(s, LM, 1.5, 7.9, "Dictionary counts per 1,000 words of the outlook section, by release quarter")
line_chart(s, LM, 1.85, 7.9, 3.75, [qlabel(q) for q in tq],
           [("Uncertainty", textq["unc_per1k"].round(2).tolist(), C["teal"], 2.25),
            ("Economic weakening", textq["weak_adj_per1k"].round(2).tolist(), C["bar_d"], 2.25),
            ("Credit constraint", textq["credit_per1k"].round(2).tolist(), C["amber"], 2.75)],
           vmin=0, vmax=8, major=2, fmt="0", skip=4, name="FOMC dictionary measures")
ev = [("2023 Q2–Q4", "Credit-constraint sentences jump (18, 13, 11) after the March 2023 meeting: SVB, Signature Bank, Credit Suisse"),
      ("2025 Q2–Q3", "Uncertainty peaks; the word “tariff” appears 34 and 48 times")]
for i, (hd, body) in enumerate(ev):
    x = LM + i * 4.0
    box(s, x, 5.75, 3.9, 1.12, C["amber_l"] if i == 0 else C["tint"], r=0.12)
    text(s, x + 0.2, 5.75, 3.55, 1.12, [[(hd + ": ", {"bold": True, "color": C["amber"] if i == 0 else C["teal"]}), (body, {})]],
         size=14, anchor="m", m=(0, 0, 0, 0))
caption(s, 8.9, 1.5, 3.8, "Three ways to measure the text")
meth = [("Dictionaries", "Word counts per 1,000 words, with negation and price-context rules"),
        ("FinBERT", "Hugging Face model for financial text: share of negative sentences"),
        ("TF-IDF", "One “tightening score” fitted on the 15 training quarters only")]
for i, (hd, body) in enumerate(meth):
    yy = 1.95 + i * 1.66
    box(s, 8.9, yy, 3.83, 1.5, C["mist"], r=0.12)
    badge(s, 9.1, yy + 0.2, 0.46, str(i + 1), size=14)
    text(s, 9.72, yy + 0.18, 2.9, 0.4, hd, size=16, bold=True, color=C["teal"], m=(0, 0, 0, 0))
    text(s, 9.1, yy + 0.72, 3.45, 0.72, body, size=14, m=(0, 0, 0, 0))
footer(s, 11)
notes(s, """
[Part 3 · about 1 minute]
We measured the FOMC outlook sections in three ways.
Dictionaries count uncertainty words, economic-weakening words, and sentences about tight credit, per 1,000 words, with rules for negation and for words about prices, like "inflation slowed".
FinBERT, a Hugging Face model trained on financial text, labels each sentence, and we use the share labeled negative.
TF-IDF gives one "tightening score", fitted on the 15 training quarters only.
The measures clearly follow events. Credit-constraint language is almost zero, except right after the March 2023 meeting, which discussed Silicon Valley Bank, Signature Bank, and Credit Suisse. Uncertainty peaked in 2025 Q2 and Q3, when the word "tariff" appears 34 and 48 times.
So the minutes describe the cycle well. The question is whether they predict anything.
If asked about validation: the first dictionary check was 60 sentences labeled by an AI assistant (precision 90% for uncertainty and credit, 71% for weakening). A human review of 240 sentences by two team members was prepared but not finished when we wrote the report, and FinBERT's labels are not validated yet.
""")

# ===== 12. Quarter-level test =======================================
s = new_slide(prs)
title(s, "At the quarter level, text adds little")
funnel = [("1", "Raw levels", "0.46", "median |correlation| between text and the later sector change (TF-IDF: 0.80–0.90)"),
          ("2", "Use changes", "0.09", "median |correlation| once we use quarter-to-quarter changes: one shared slow cycle"),
          ("3", "Control for trend + macro", "1 of 40", "tests at p < .05, about what chance gives, and with the opposite sign"),
          ("4", "Out-of-sample forecasts", "10 of 40", "text cases that lowered the error; only 4 by 10% or more (macro: 8 of 8)")]
cw, gap = 2.8, 0.31
for i, (n, hd, big, body) in enumerate(funnel):
    x = LM + i * (cw + gap)
    hot = i >= 2
    box(s, x, 1.55, cw, 4.25, C["amber_l"] if hot else C["tint"], r=0.15)
    badge(s, x + 0.25, 1.8, 0.5, n, fill=C["amber"] if hot else C["teal"], size=16)
    text(s, x + 0.25, 2.42, cw - 0.45, 0.7, hd, size=17, bold=True, m=(0, 0, 0, 0))
    text(s, x + 0.25, 3.15, cw - 0.45, 0.85, big, size=40, bold=True, font=HEAD,
         color=C["amber"] if hot else C["teal"], m=(0, 0, 0, 0), anchor="m")
    text(s, x + 0.25, 4.1, cw - 0.45, 1.6, body, size=14, color=C["text"], m=(0, 0, 0, 0))
    if i < 3:
        box(s, x + cw + 0.05, 3.42, 0.21, 0.36, C["bar"], shape="chevron")
box(s, LM, 6.0, CW, 0.82, C["mist"], r=0.12)
text(s, LM + 0.25, 6.0, CW - 0.5, 0.82,
     [("Why the quarter level? ", {"bold": True, "color": C["teal"]}),
      ("Every bank gets the same text in a quarter, so there are only 22 text observations (15 for training), not 100,000.", {})],
     size=15, anchor="m", m=(0, 0, 0, 0))
footer(s, 12)
notes(s, """
[Part 3 · about 1 minute 15 seconds]
Every bank gets the same text in a quarter, so we really have only 22 observations, not 100,000. So we tested the text at the quarter level, in four steps.
Step 1: raw correlations look strong: median 0.46, and 0.80 to 0.90 for the TF-IDF score.
Step 2: but text and credit quality share one slow movement: easy policy and falling ratios in 2021 and 2022, then tightening and rising ratios. When we use quarter-to-quarter changes, the median correlation drops to 0.09.
Step 3: after removing the sector trend, the fed funds rate, and the Baa credit spread, only 1 of 40 tests was significant. That is about what chance alone would give, and it had the opposite sign to our hypothesis.
Step 4: in out-of-sample forecasts, the macro indicators improved all 8 group-horizon cases, but text improved only 10 of 40, and by 10% or more in only 4.
We also checked at the bank level over 18 backtest quarters, by size, loan type, and period: text never helped significantly (backup slide).
If asked "What are the 40 tests?": 5 text measures times 4 bank groups times 2 horizons (one and four quarters ahead). We used a rotation test that shifts the text series in time to keep its slow pattern.
""")

# ===== 13. Forecast results =========================================
s = new_slide(prs)
title(s, "Only one model beat persistence: by 1.2%")
mlist = ["Two-part (zero? then size)", "Log target (boosting)", "Lasso", "Ridge", "Random forest",
         "Boosting (squared error)", "Boosting (absolute error)"]
mlab = ["Two-part model", "Log target (boosting)", "Lasso", "Ridge", "Random forest",
        "Boosting, squared error", "Boosting, absolute error"]
pct = [round((test.loc[m, "MAE"] / pers_mae - 1) * 100, 1) for m in mlist]
caption(s, LM, 1.5, 7.4, "Test MAE vs persistence, 2026 Q1–Q3 (%; below zero = better)")
bar_chart(s, LM, 1.85, 7.4, 4.75, mlab[::-1], pct[::-1],
          [C["teal"]] + [C["bar"]] * 6, '+0.0"%";−0.0"%"', gap=40, vmin=-3, vmax=14,
          label_low=True, name="Models vs persistence")
best = test.loc["Boosting (absolute error)", "MAE"]
rc = [("MAE", [("%.4f" % best, {"color": C["teal"]}), ("  vs %.4f" % pers_mae, {"size": 20, "color": C["muted"]})],
       "best model vs persistence (percentage points)"),
      ("95%", [("0.7%–1.7%", {"color": C["teal"]})], "interval of the gain, from 2,000 resamples of banks"),
      ("Quarters", [("6 of 7", {"color": C["teal"]})], "held-out quarters won; every squared-error model won 0 of 7 on MAE")]
for i, (_, big, lab) in enumerate(rc):
    yy = 1.55 + i * 1.38
    box(s, 8.3, yy, 4.43, 1.22, C["tint"], r=0.12)
    text(s, 8.5, yy + 0.08, 4.05, 0.58, [{"runs": big}], size=28, bold=True, font=HEAD, m=(0, 0, 0, 0), anchor="m")
    text(s, 8.5, yy + 0.64, 4.05, 0.54, lab, size=14, color=C["text"], m=(0, 0, 0, 0))
box(s, 8.3, 5.7, 4.43, 0.92, C["amber_l"], r=0.12)
text(s, 8.5, 5.7, 4.05, 0.92, [("Lesson: ", {"bold": True, "color": C["amber"]}),
                              ("matching the loss to the measure mattered more than complexity.", {})],
     size=14, anchor="m", m=(0, 0, 0, 0))
footer(s, 13)
notes(s, """
[Part 3 · about 1 minute 15 seconds]
Now RQ1. All models predict the change in the ratio from 12 financial features; the forecast is the current ratio plus that change. Settings were chosen on 2025, and the final models were tested once on 2026.
The chart shows how much worse or better each model's test MAE is than persistence. Grey bars are worse. Ridge, lasso, random forest, and boosting trained on squared error were 4.8% to 7.3% worse, and they lost in all seven held-out quarters. The log target and the two-part model, which the instructor suggested, were 11% to 12% worse.
Only boosting trained on absolute error beat persistence: MAE 0.2786 against 0.2819, which is 1.2% better, with a 95% interval of 0.7% to 1.7%, and better in 6 of 7 quarters.
The lesson: matching the training loss to the measure mattered more than model complexity.
If asked about RMSE: squared-error models had a slightly lower RMSE, but in the test the gain was under 0.5% and within chance.
""")

# ===== 14. Why persistence wins =====================================
s = new_slide(prs)
title(s, "Why persistence is so hard to beat")
eg = errg.set_index(["model", "group"])
grp = [("Stable (within 0.1 pp)", "Stable", C["teal"]),
       ("Improved (fell 0.1 pp or more)", "Improved", C["teal_m"]),
       ("Worsened 0.1-0.5 pp", "Worse 0.1–0.5", C["bar"]),
       ("Worsened 0.5 pp or more", "Worse 0.5+", C["amber"])]
shares = [eg.loc[("Persistence", g), "share_of_pairs"] for g, _, _ in grp]
caption(s, LM, 1.5, CW, "All 30,178 held-out bank pairs, by their actual next-quarter change")
xx = LM
for (g, lab, col), sh in zip(grp, shares):
    ww = CW * sh
    box(s, xx, 1.9, ww - 0.04, 0.62, col, shape="rect")
    text(s, xx, 1.9, ww - 0.04, 0.62, "%s %d%%" % (lab, round(sh * 100)) if sh > 0.12 else "%d%%" % round(sh * 100),
         size=14, bold=True, color=C["white"], align="c", anchor="m", m=(0.02, 0, 0.02, 0))
    xx += ww
text(s, LM + CW * (1 - shares[3]) - 1.6, 2.56, 1.6 + CW * shares[3] - 0.04, 0.3, "Worse 0.5+ pp", size=12,
     color=C["amber"], bold=True, align="r", m=(0, 0, 0, 0))


def mae(m, g):
    return eg.loc[(m, g), "MAE"]


trio = [("Stable banks · 56%", "Persistence wins", grp[0][0], C["teal"],
         "Models predict a little change for every bank, so small errors add up."),
        ("Improving banks · 21%", "Models win", grp[1][0], C["teal_m"],
         "High ratios tend to fall back: mean reversion is the main signal in the features."),
        ("Big deteriorations · 8%", "Nobody sees them", grp[3][0], C["amber"],
         "40% of persistence’s total error. Causes (one bad loan at a small bank) are not in quarterly data.")]
cw, gap = 3.85, 0.29
for i, (hd, verdict, g, col, body) in enumerate(trio):
    x = LM + i * (cw + gap)
    box(s, x, 3.05, cw, 3.6, C["amber_l"] if i == 2 else C["tint"], r=0.15)
    text(s, x + 0.25, 3.2, cw - 0.5, 0.4, hd, size=17, bold=True, color=C["text"], m=(0, 0, 0, 0))
    text(s, x + 0.25, 3.6, cw - 0.5, 0.36, verdict, size=14, bold=True, color=C["amber"] if i == 2 else C["teal"], m=(0, 0, 0, 0))
    for j, (mn, ml) in enumerate([("Persistence", "Persistence"), ("Random forest", "Random forest")]):
        yy = 4.08 + j * 0.55
        text(s, x + 0.25, yy, 1.9, 0.48, ml, size=14, color=C["muted"], anchor="m", m=(0, 0, 0, 0))
        text(s, x + 2.1, yy, 1.45, 0.48, "%.3f" % mae(mn, g), size=24, bold=True, font=HEAD,
             color=C["text"], anchor="m", align="r", m=(0, 0, 0, 0))
    text(s, x + 0.25, 5.25, cw - 0.5, 1.3, body, size=14, color=C["text"], m=(0, 0, 0, 0))
text(s, LM, 6.7, CW, 0.3, "Numbers are MAE in percentage points (validation and test pairs). Boosting with absolute error predicts almost no change for 46% of banks, so it keeps most of persistence’s accuracy.",
     size=10, color=C["muted"], m=(0, 0, 0, 0))
footer(s, 14)
notes(s, """
[Part 3 · about 1 minute]
Why is persistence so hard to beat? The bar shows all 30,178 held-out bank pairs.
56% are stable. For them persistence is almost exact, error 0.029, while the random forest predicts a little change for every bank and gets 0.073.
21% improved. Here the models win, 0.435 against 0.515, because high ratios tend to come back down. That mean reversion is the main information in the features.
8% deteriorated by half a point or more. Nobody predicted them: these big jumps are 40% of persistence's total error, and their causes, like one large loan going bad at a small bank, are not visible in quarterly balance sheets.
Add it up: many small losses on stable banks outweigh the gains on improving banks. Boosting with absolute error predicts almost no change for 46% of banks, so it keeps persistence's accuracy on stable banks and still gets most of the gain on improving ones.
""")

# ===== 14b. Backtest ================================================
s = new_slide(prs)
title(s, "Not a lucky year: an 18-quarter backtest", "Each quarter from 2022 to 2026, models refitted only on what was known at the time")
pic(s, "fig_backtest_by_quarter.png", LM, 1.55, w=CW)
bt = [("15 of 18", "quarters in which the model beat “no change”, by 2.0% on average"),
      ("16% = 16%", "2023 bank stress: the classifier was no better than sorting by today’s ratio"),
      ("1.44 vs 1.37", "error on banks that jumped 0.5 pp or more: model vs “no change”")]
cw, gap = 3.85, 0.29
for i, (big, lab) in enumerate(bt):
    stat_card(s, LM + i * (cw + gap), 5.85, cw, 1.1, big, lab, big_size=22, label_size=13,
              fill=C["amber_l"] if i == 2 else C["tint"], big_color=C["amber"] if i == 2 else C["teal"])
footer(s)
notes(s, """
[Part 3 · about 1 minute]
Was 2026 just a lucky test year? To check, we did a rolling backtest, which we learned about in class: for every quarter from 2022 to 2026, we retrained the models using only what was known at that time and predicted the next quarter. That gives 18 out-of-sample quarters instead of 7, including the 2023 banking stress, shaded orange.
Left: the model beat "no change" in 15 of 18 quarters, by 2% on average. The gains were biggest in 2022, when high ratios were still falling after the pandemic.
Right: the watchlist classifier usually beat sorting by the current ratio, but not in the 2023 stress: 16% each. The 2023 failures came from deposit runs and interest-rate losses, not from bad loans.
And for the banks that matter most, the ones that jumped by half a point or more, the model was not better than "no change": error 1.44 against 1.37. No model sees those jumps coming.
""")

# ===== 15. Ranking ==================================================
s = new_slide(prs)
title(s, "A classifier ranks best, but barely")
rk = [("Logistic regression: P(rise of 0.5 pp or more)", "Logistic regression (classifier)", C["teal"]),
      ("Boosting classifier: P(rise of 0.5 pp or more)", "Boosting classifier", C["teal"]),
      ("Current ratio (highest first)", "Current ratio, highest first", C["amber"]),
      ("Boosting (squared error): predicted change", "Boosting: predicted change", C["bar"]),
      ("Last change (largest rise first)", "Last change, largest first", C["bar"]),
      ("Random forest: predicted change", "Random forest: predicted change", C["bar"]),
      ("Ridge: predicted change", "Ridge: predicted change", C["bar"]),
      ("Random order", "Random order", C["bar_d"])]
p100 = [rank_t.loc[k, "precision@100"] * 100 for k, _, _ in rk]
caption(s, LM, 1.5, 7.6, "Precision of the top 100 banks: share that rose 0.5 pp or more (test, %)")
bar_chart(s, LM, 1.85, 7.6, 4.8, [l for _, l, _ in rk][::-1], [round(v, 1) for v in p100][::-1],
          [c for _, _, c in rk][::-1], '0.0"%"', gap=35, vmin=0, vmax=33, name="Precision at 100")
base = rank_t.loc["Random order", "worsened"] / rank_t.loc["Random order", "banks"] * 100
rc = [("Base rate", "%.1f%%" % base, "of banks rise 0.5 pp or more (about 347 per quarter)"),
      ("Recall at 100", "7.6%", "of all deteriorating banks are in the top 100"),
      ("Top 200", "22.7% vs 23.5%", "classifier vs current ratio; it beat the ratio at the top 100 in only 2 of 7 quarters"),
      ("Regression", "AUC 0.43–0.45", "ranking by predicted change is worse than random")]
for i, (hd, big, lab) in enumerate(rc):
    yy = 1.55 + i * 1.29
    box(s, 8.5, yy, 4.23, 1.15, C["amber_l"] if i == 3 else C["tint"], r=0.12)
    text(s, 8.7, yy + 0.08, 1.6, 0.36, hd, size=13, bold=True, color=C["muted"], m=(0, 0, 0, 0))
    text(s, 10.2, yy + 0.04, 2.38, 0.44, big, size=20, bold=True, font=HEAD,
         color=C["amber"] if i == 3 else C["teal"], m=(0, 0, 0, 0), align="r")
    text(s, 8.7, yy + 0.48, 3.88, 0.62, lab, size=14, color=C["text"], m=(0, 0, 0, 0))
text(s, LM, 6.72, CW, 0.3, "Adding FOMC text to the classifier left its test average precision unchanged (0.170). Averages over 2026 Q1–Q3, 4,188 to 4,259 banks per quarter.",
     size=10, color=C["muted"], m=(0, 0, 0, 0))
footer(s, 15)
notes(s, """
[Part 4 · about 1 minute 15 seconds]
MAE does not tell an analyst which banks to review. So we defined substantial deterioration as a rise of 0.5 points or more next quarter. That is 8.2% of banks, about 347 per quarter. Then we ranked banks in several ways.
The chart shows precision at 100: the share of the top 100 banks that really deteriorated. The two classifiers trained for this event did best, about 27%, more than three times the base rate. But sorting by the current ratio, which any analyst can do for free, got 24%, and the classifier beat it at the top 100 in only 2 of 7 quarters.
Recall is low for everyone: the top 100 contain only 7.6% of the deteriorating banks.
The regression forecasts rank worse than random (AUC 0.43 to 0.45), because they expect high-ratio banks to improve, but those are also the banks most likely to jump.
Adding FOMC text to the classifier did not change its average precision, 0.170 either way. That is our answer to RQ3 for ranking.
""")

# ===== 15b. Watchlist length ========================================
s = new_slide(prs)
title(s, "How long should the watchlist be?", "The cut-off comes from review capacity and the cost of a missed bank, not from 50%")
pic(s, "fig_threshold_confusion.png", LM, 1.55, w=CW)
cuts = [("0 banks", "flagged at the default 50% cut-off: only 8% of banks deteriorate"),
        ("25% · 7%", "top 100 per quarter: precision and recall. Few false alarms, many misses"),
        ("14% · 63%", "screening cut-off (1,549 banks): catches most, many extra reviews"),
        ("Why 0.5 pp?", "95th percentile of changes; doubles the median bank’s ratio; ~350 banks/quarter")]
cw, gap = 2.9, 0.18
for i, (big, lab) in enumerate(cuts):
    stat_card(s, LM + i * (cw + gap), 5.6, cw, 1.4, big, lab, big_size=20, label_size=12,
              fill=C["amber_l"] if i == 0 else C["tint"], big_color=C["amber"] if i == 0 else C["teal"])
footer(s)
notes(s, """
[Part 4 · about 1 minute]
A classifier gives each bank a probability. Where do we draw the line?
Only 8% of banks deteriorate, so the model almost never says "more likely than not". At the usual 50% cut-off it flags zero banks. That is the class-imbalance problem from class.
The two confusion matrices show the trade-off. If the team can review 100 banks a quarter, one in four flagged banks really deteriorates, but we catch only 7% of them: few false alarms, which are Type I errors, but many missed banks, Type II errors. With a screening cut-off we catch 63%, but we flag about 1,500 banks a quarter.
For bank monitoring a missed problem bank usually costs more than an extra review, so the cut-off should come from the team's capacity and costs. Weighting the classes during training did not improve the ranking.
Why 0.5 percentage point as "substantial"? It is the 95th percentile of quarterly changes, it more than doubles the ratio of the median bank, and it gives a list of about 350 banks a quarter.
Note: these numbers come from a refit of the classifier, so precision at 100 is 25% here and 27% on the previous slide; the difference is the scikit-learn version.
""")

# ===== 16. Answers ==================================================
s = new_slide(prs)
title(s, "Answers to our research questions")
ans = [("RQ1", "Bank data beat persistence in every test quarter (H1)", "Not supported", C["amber"],
        "Only absolute-error boosting won, by 1.2%. For ranking, a classifier reaches about 3× the base rate, but the current ratio is close."),
       ("RQ2", "More worried FOMC language → rising sector ratios (H2)", "Descriptive only", C["teal_m"],
        "Language matches the 2022 tightening, 2023 bank stress, and 2025 tariffs, but adds nothing reliable beyond trend and macro data."),
       ("RQ3", "Text lowers bank-level errors and improves rankings (H3)", "Not supported", C["amber"],
        "Same text for every bank in a quarter, and 15 training quarters are too few to learn from.")]
for i, (rq, hyp, verdict, col, body) in enumerate(ans):
    yy = 1.55 + i * 1.5
    box(s, LM, yy, CW, 1.35, C["mist"], r=0.15)
    badge(s, LM + 0.25, yy + 0.3, 0.75, rq, size=14)
    text(s, LM + 1.25, yy + 0.14, 6.6, 0.4, hyp, size=16, bold=True, m=(0, 0, 0, 0))
    text(s, LM + 1.25, yy + 0.55, 8.4, 0.75, body, size=14, color=C["text"], m=(0, 0, 0, 0))
    box(s, LM + CW - 2.45, yy + 0.38, 2.2, 0.6, col, r=0.3)
    text(s, LM + CW - 2.45, yy + 0.38, 2.2, 0.6, verdict, size=15, bold=True, color=C["white"],
         align="c", anchor="m", m=(0.05, 0, 0.05, 0))
box(s, LM, 6.12, CW, 0.75, C["ink"], r=0.12)
text(s, LM + 0.3, 6.12, CW - 0.6, 0.75,
     [("Main lesson: ", {"bold": True, "color": C["amber"]}),
      ("when most banks barely change, persistence is a strong benchmark, and the evaluation measure must match the decision.", {"color": C["white"]})],
     size=15, anchor="m", m=(0, 0, 0, 0))
footer(s, 16)
notes(s, """
[Part 4 · about 1 minute]
To sum up our research questions.
RQ1: H1, that models beat persistence in every quarter, is not supported. Only one model won, by 1.2%. For ranking, a classifier helps, but modestly.
RQ2: H2 is supported only descriptively. The language matches the 2022 tightening, the 2023 bank stress, and the 2025 tariff discussion, but it adds nothing reliable beyond the trend and macro data. With 22 quarters we cannot say whether the minutes lead credit quality or both react to the same events.
RQ3: H3 is not supported. Every bank gets the same text in a quarter, and 15 training quarters are too few.
Main lesson: when most banks barely change, persistence is a strong benchmark, and the evaluation measure must match the decision.
""")

# ===== 17. Recommendations ==========================================
s = new_slide(prs)
title(s, "Recommendations for credit-risk analysts")
recs = [("Benchmark against persistence", "Use “no change” as the default forecast; train on absolute error for typical-bank forecasts."),
        ("Build watchlists with a ranking model", "A deterioration classifier, or at least sort by current ratio; judge it by precision and recall at the number of banks you can review."),
        ("Set warning thresholds by bank size", "A one-point rise is routine for a $50M bank but rare for a large bank."),
        ("Review multivariate outliers by hand", "Specialized banks, recent mergers, and banks with credit problems moved about 3× as much next quarter."),
        ("Read FOMC minutes as context", "Not as a model input, until a longer history or bank-specific text is available.")]
for i, (hd, body) in enumerate(recs):
    yy = 1.5 + i * 1.05
    badge(s, LM, yy + 0.12, 0.62, str(i + 1), fill=C["amber"] if i == 1 else C["teal"], size=20)
    text(s, LM + 0.9, yy + 0.04, 11.2, 0.4, hd, size=18, bold=True, m=(0, 0, 0, 0))
    text(s, LM + 0.9, yy + 0.45, 11.2, 0.5, body, size=15, color=C["muted"], m=(0, 0, 0, 0))
footer(s, 17)
notes(s, """
[Part 4 · about 1 minute]
Five recommendations for credit-risk analysts.
One: use persistence as the default forecast and as the benchmark for any model, and train on the loss that matches the purpose: absolute error for typical-bank forecasts.
Two: build watchlists with a classifier for substantial deterioration, or at least by sorting on the current ratio, and judge the list by precision and recall at the number of banks the team can actually review, not by MAE or RMSE.
Three: set warning thresholds by size group.
Four: review multivariate outliers by hand; they moved about three times as much as other banks next quarter.
Five: read FOMC minutes as context about the policy environment, not as a model input, until a longer history or bank-specific text is available.
""")

# ===== 17b. Keeping it running ======================================
s = new_slide(prs)
title(s, "Keeping it running each quarter", "Refresh, test, check for drift, and show the result in a dashboard")
pic(s, "dashboard_watchlist.png", LM, 1.55, w=6.9, folder=HERE)
ops = [("1 command", "new FDIC release (~30–35 days after quarter end) or new minutes → rerun everything in order"),
       ("28 tests", "row counts, ratio recomputed, no feature uses future data, splits in time order"),
       ("Data drift: low", "only equity/assets moved (PSI 0.13); other inputs stable"),
       ("Concept drift: yes", "sharp-rise rate 3.8% (2021) → 8.2% (2026): retrain and recalibrate each quarter")]
for i, (big, lab) in enumerate(ops):
    stat_card(s, 7.75, 1.55 + i * 1.3, 4.98, 1.18, big, lab, big_size=20, label_size=13,
              fill=C["amber_l"] if i == 3 else C["tint"], big_color=C["amber"] if i == 3 else C["teal"])
source(s, "Interactive dashboard: dashboard/index.html (opens offline). Watchlist per quarter with supporting indicators and the Fed sentences behind the text measures.", y=6.74)
footer(s)
notes(s, """
[Part 4 · about 1 minute · you can switch to the live dashboard here]
How would an analyst team use this every quarter?
One command reruns the whole pipeline when the FDIC publishes new data, about 30 to 35 days after quarter end, or when new minutes come out.
28 automated tests run first: they check row counts, that the target can be recomputed, that no feature uses future data, and that the splits are in time order.
Then we check for drift. Data drift is low: only the equity-to-assets ratio shifted, with a population stability index of 0.13. But there is concept drift: the share of banks with a sharp rise doubled from 3.8% in 2021 to 8.2% in 2026, and the classifier under-predicts it, so it should be retrained and recalibrated every quarter.
The result is shown in this interactive dashboard: the watchlist for each quarter, each bank's supporting indicators, and the sentences from the Fed minutes behind our text measures.
""")

# ===== 18. Limitations and AI =======================================
s = new_slide(prs)
title(s, "Limitations and our use of AI")
box(s, LM, 1.55, 5.95, 5.1, C["mist"], r=0.15)
text(s, LM + 0.3, 1.75, 5.4, 0.4, "Limitations", size=18, bold=True, color=C["teal"], m=(0, 0, 0, 0))
lim = ["Short history: 22 text quarters, about one credit cycle",
       "The FOMC text is the same for every bank",
       "Text checks incomplete: dictionary labels came from an AI assistant; the two-person human review was not finished; FinBERT is unvalidated",
       "Retrospective: today’s data versions, not those first published",
       "No bank-specific text (annual reports, enforcement actions) yet",
       "One quarter ahead, point forecasts; associations, not causes"]
text(s, LM + 0.3, 2.25, 5.4, 4.3, [{"runs": [(t, {})], "bullet": True, "space_after": 8} for t in lim],
     size=16, m=(0, 0, 0, 0))
box(s, 6.78, 1.55, 5.95, 5.1, C["tint"], r=0.15)
text(s, 7.08, 1.75, 5.4, 0.4, "How we used AI", size=18, bold=True, color=C["teal"], m=(0, 0, 0, 0))
ai = [[("Team: ", {"bold": True}), ("research questions, data sources, target, persistence benchmark, and the with/without-text comparison (proposal and November report)", {})],
      [("Claude (Anthropic): ", {"bold": True}), ("used by Rui Zhang for the data, code, figures, and report draft, and by Shiyue Qiu for the final EDA, backtest, tests, dashboard, and this deck", {})],
      [("Methods: ", {"bold": True}), ("published methods used unchanged (scikit-learn, FinBERT)", {})],
      [("Numbers: ", {"bold": True}), ("every number comes from the code in our project folder", {})]]
text(s, 7.08, 2.25, 5.4, 4.3, [{"runs": r, "bullet": True, "space_after": 8} for r in ai], size=16, m=(0, 0, 0, 0))
footer(s, 18)
notes(s, """
[Part 4 · about 1 minute]
Our limitations. The period is short: 22 quarters, about one credit cycle, and the quarter-level forecasts rest on 5 to 11 predictions each. The text is the same for every bank. The dictionary check rests on labels from an AI assistant, the independent review by two team members was not finished for the report, and FinBERT's labels are not validated. We used today's data versions, which may include later revisions. We forecast only one quarter ahead and only point values, and we describe associations, not causes.
We also did not use the data versions first published at each date, so our results are retrospective, and we have no bank-specific text yet; annual reports or enforcement actions would be the next step.
How we used AI: our team set the research questions, the data sources, the target, the persistence benchmark, and the with/without-text comparison in our proposal and November report. Rui used Claude, an AI assistant from Anthropic, to download the data, write and run the code, make the figures and tables, and draft the report. For the final version, Shiyue used Claude to add the foundational EDA, the backtest, the tests, the dashboard, and this deck. Every number comes from the code in our project folder.
If asked "What did you do yourself?": answer honestly for your own part.
""")

# ===== 19. Questions ================================================
s = new_slide(prs, dark=True)
text(s, LM, 1.7, 8.4, 1.1, "Thank you", size=54, bold=True, font=HEAD, color=C["white"], m=(0, 0, 0, 0))
text(s, LM, 2.85, 8.4, 0.7, "Questions?", size=32, color=C["amber"], bold=True, m=(0, 0, 0, 0))
text(s, LM, 4.0, 8.4, 1.3,
     [{"runs": [("Persistence is a strong benchmark: only one model beat it, by 1.2%.", {})], "bullet": True, "bullet_color": C["amber"], "space_after": 6},
      {"runs": [("Rank banks with a model built for ranking; the current ratio is close.", {})], "bullet": True, "bullet_color": C["amber"], "space_after": 6},
      {"runs": [("FOMC minutes describe the cycle but add no reliable forecast information.", {})], "bullet": True, "bullet_color": C["amber"]}],
     size=17, color=C["on_dark"], m=(0, 0, 0, 0))
text(s, LM, 5.95, 8.4, 0.4, "Shiyue Qiu  ·  Minh Tung Nguyen  ·  Mehak Agrawal  ·  Rui Zhang",
     size=16, bold=True, color=C["white"], m=(0, 0, 0, 0))
text(s, LM, 6.4, 8.4, 0.35, "Data: FDIC BankFind Suite · Federal Reserve FOMC minutes · FRED (St. Louis Fed)",
     size=12, color=C["on_dark_m"], m=(0, 0, 0, 0))
for i, bw in enumerate(bars):
    yy = 1.55 + i * 0.6
    flagged = i == 2
    box(s, 9.55, yy + 0.08, 0.26, 0.26, C["amber"] if flagged else C["teal_m"], shape="oval")
    box(s, 10.0, yy, bw, 0.42, C["amber"] if flagged else C["teal"], r=0.1)
notes(s, """
[Q&A · 5 to 8 minutes]
Quick answers to likely questions:
- "Is 1.2% worth it?" It is real (interval 0.7% to 1.7%, 6 of 7 quarters) but small. The useful part is the lesson: train on the loss you are judged on.
- "Why did squared-error models lose?" Squared error rewards fixing the few large errors, so the models predict some change for every bank. MAE rewards being exactly right for the many stable banks.
- "Only 22 quarters, can you conclude anything?" We can say the text added nothing reliable in this period. We cannot say it never helps; that needs a longer history.
- "FinBERT was not validated?" Correct. Our main text result holds for all five measures, including the dictionaries and TF-IDF.
- "Why not predict bank failures?" Failures are very rare in 2021 to 2026; the ratio is continuous and reported by every bank every quarter.
- "Which features mattered?" The current ratio and the most recent change: mean reversion. Profitability, growth, and capital added little.
- "Did you try advanced imputation?" Yes, nine methods: KNN was most accurate on hidden values, but forecasts barely changed because the test data have almost no missing values.
- "How did you avoid data leakage?" Time-based splits, features from past quarters only, TF-IDF fitted on training quarters only, prediction point 60 days after quarter end; automated tests check this.
- "Why not more complex models, like deep learning?" Complexity was not the bottleneck: most banks barely move, and the big jumps are not in the data. Even boosting beat a no-change forecast by only 1 to 2%.
Backup slides after this one: the full model table, the quarter-level forecast table, text by subgroup, threshold choices, and imputation methods.
""")

# ===== 20. Backup: models ===========================================
s = new_slide(prs)
title(s, "Backup: forecast errors by model")
val = models[models.stage == "validation"].set_index("model")
order_m = ["Persistence", "Ridge", "Lasso", "Random forest", "Boosting (squared error)",
           "Boosting (absolute error)", "Log target (boosting)", "Two-part (zero? then size)"]
lab_m = ["Persistence", "Ridge", "Lasso", "Random forest", "Boosting (squared error)",
         "Boosting (absolute error)", "Log target (boosting)", "Two-part model"]
qmae = {"Persistence": "–", "Ridge": "0", "Lasso": "0", "Random forest": "0", "Boosting (squared error)": "0",
        "Boosting (absolute error)": "6", "Log target (boosting)": "0", "Two-part (zero? then size)": "0"}
rows = []
for m, l in zip(order_m, lab_m):
    rows.append([l, "%.4f" % val.loc[m, "MAE"], "%.4f" % val.loc[m, "RMSE"], "%.4f" % test.loc[m, "MAE"],
                 "%.4f" % test.loc[m, "RMSE"], "%.4f" % test.loc[m, "MedAE"], qmae[m]])
hdr = ["Model", "Validation MAE", "Validation RMSE", "Test MAE", "Test RMSE", "Test median abs. error", "Quarters better (MAE, of 7)"]
table(s, LM, 1.6, [3.0, 1.45, 1.55, 1.3, 1.35, 1.75, 1.73], hdr, rows, size=14, row_h=0.5,
      bold={(6, 1), (6, 3), (6, 5), (6, 6)})
source(s, "Percentage points. Validation: trained on outcomes 2021 Q2–2024 Q4, evaluated on 2025 (17,514 pairs). Test: retrained through 2025 Q4, evaluated on 2026 Q1–Q3 (12,664 pairs). Report Table 8.", y=6.3)
footer(s, 20, backup=True)
notes(s, """
[Backup · use only if asked]
Full numbers behind slide 13. Persistence test MAE 0.2819; boosting with absolute error 0.2786. Squared-error models have slightly lower RMSE than persistence (0.954 to 0.955 against 0.959), but that gain is under 0.5% and within chance. Settings were chosen on 2025: RMSE for squared-error models, MAE for the absolute-error model (report Appendix D, Table D2).
""")

# ===== 21. Backup: quarter-level ====================================
s = new_slide(prs)
title(s, "Backup: quarter-level forecast errors")
rows = [["All banks", "1", "0.025", "0.028", "0.021", "0.021 (TF-IDF)", "0 of 5"],
        ["All banks", "4", "0.023", "0.091", "0.054", "0.034 (TF-IDF)", "2 of 5"],
        ["Under $1B", "1", "0.036", "0.026", "0.023", "0.023 (uncertainty)", "1 of 5"],
        ["Under $1B", "4", "0.119", "0.090", "0.046", "0.041 (credit constraint)", "1 of 5"],
        ["$1B–$10B", "1", "0.036", "0.037", "0.027", "0.026 (FinBERT)", "1 of 5"],
        ["$1B–$10B", "4", "0.103", "0.082", "0.058", "0.049 (weakening)", "2 of 5"],
        ["Over $10B", "1", "0.030", "0.029", "0.026", "0.026 (weakening)", "1 of 5"],
        ["Over $10B", "4", "0.055", "0.119", "0.068", "0.048 (TF-IDF)", "2 of 5"]]
hdr = ["Group", "Quarters ahead", "Average change so far", "Sector trend", "Trend + macro", "Trend + macro + best text", "Text measures that lower MAE"]
table(s, LM, 1.6, [1.75, 1.3, 1.8, 1.45, 1.5, 2.6, 1.73], hdr, rows, size=14, row_h=0.5)
source(s, "Out-of-sample MAE of the sector-ratio change (pp); expanding window, first fit on 10 quarters: 11 forecasts at 1 quarter, 5 at 4 quarters. Macro = fed funds rate and Baa spread. Report Table 7.", y=6.3)
footer(s, 21, backup=True)
notes(s, """
[Backup · use only if asked]
Numbers behind slide 12, step 4. Macro indicators lowered the error in all 8 group-horizon cases. Adding one text measure lowered it further in only 10 of 40 cases. Note that for all banks four quarters ahead, the simple "average change so far" was best of all (0.023). Each cell rests on only 11 or 5 forecasts, so differences are fragile.
""")

# ===== 22. Backup: text by subgroup ================================
s = new_slide(prs)
title(s, "Backup: does text help any group of banks?")
pic(s, "fig_text_increment_subgroups.png", LM + 0.6, 1.4, w=CW - 1.2)
source(s, "Financial + text minus financial only, 18 backtest quarters; 95% intervals from 500 resamples of banks. "
          "Banks in a quarter share the same text, so the real uncertainty is larger than shown.", y=6.62)
footer(s, backup=True)
notes(s, """
[Backup · use only if asked]
In none of the 11 comparisons, by size, loan specialization, or period, did adding the five text features lower the error or raise average precision with an interval that excludes zero. In six the error was slightly higher, most in the 2025 tariff quarters. The intervals resample banks, but every bank in a quarter shares the same text, so the honest sample size for the text is the number of quarters.
""")

# ===== 23. Backup: thresholds =======================================
s = new_slide(prs)
title(s, "Backup: other definitions of a “sharp rise”")
thd = pd.read_csv(os.path.join(DATA, "threshold_definitions.csv"))
rows = [[r["definition"].replace(">=", "≥"), "%.1f%%" % (r["test_rate"] * 100), "%.0f" % r["banks_per_quarter"],
         "%.3f" % r["AP classifier"], "%.3f" % r["AP current ratio"], "%.0f%%" % (r["P@100 classifier"] * 100),
         "%.0f%%" % (r["P@100 current ratio"] * 100)] for _, r in thd.iterrows()]
table(s, LM, 1.6, [3.4, 1.3, 1.4, 1.5, 1.55, 1.5, 1.48],
      ["Definition", "Test rate", "Banks / quarter", "AP classifier", "AP current ratio", "Top-100 precision, classifier", "Top-100 precision, ratio"],
      rows, size=14, row_h=0.55)
source(s, "Test quarters 2026 Q1–Q3. The classifier has higher average precision at every threshold; in the top 100 its edge is small and disappears for rarer events.", y=5.0)
footer(s, backup=True)
notes(s, """
[Backup · use only if asked]
We compared our 0.5 percentage point threshold with 0.25, 1.0, and two standard deviations of the bank's size group. The classifier always has a higher average precision than sorting by the current ratio. In the top 100 it is ahead by about 1 to 2 points at 0.25 and 0.5, and slightly behind for the rarer events.
""")

# ===== 24. Backup: imputation =======================================
s = new_slide(prs)
title(s, "Backup: nine imputation methods")
acc = pd.read_csv(os.path.join(DATA, "imputation_accuracy_with_clustering.csv"))
acc = acc[acc.feature == "ncl_vol4"].set_index("imputer")
eff = pd.read_csv(os.path.join(DATA, "imputation_forecast_effect_with_clustering.csv"))
eff = eff[eff.stage == "test"].set_index("variant")
imp = [("Median (draft)", "Median"), ("Median + missing indicators", None), ("KNN (k = 10)", "KNN (k = 10)"),
       ("Iterative (Bayesian ridge)", "Iterative (Bayesian ridge)"),
       ("Peer-group median (size x specialization)", "Peer-group median (size x specialization)"),
       ("K-means cluster median (k = 8)", "K-means cluster median (k = 8)"),
       ("Volatility from 2-4 quarters + history length", None),
       ("Train only on banks with 4 quarters of history", None), ("No imputation (boosting splits on missing)", None)]
rows = [[k.replace(" x ", " × "), "%.3f" % acc.loc[a, "MAE"] if a else "–", "%.4f" % eff.loc[k, "MAE"]] for k, a in imp]
table(s, LM, 1.5, [6.4, 2.6, 2.4], ["Method", "Error on hidden volatility values", "Test forecast MAE"], rows, size=13, row_h=0.47)
footer(s, backup=True)
notes(s, """
[Backup · use only if asked]
To test imputation, we hid known values in real missing-value patterns and filled them back in. KNN recovered volatility best, 0.086 against 0.182 for the median. A peer-group median was no better than the overall median, and k-means clusters failed on loan growth because extreme banks form their own clusters. Iterative imputation failed on growth rates. For forecasting all nine choices give almost the same test MAE, because missing values are concentrated at the start of the training data.
""")


add_sections(prs, [("Part 1 – Question, data, pipeline", [0, 1, 2, 3, 4, 5]),
                   ("Part 2 – Preparation and exploration", [6, 7, 8, 9, 10, 11]),
                   ("Part 3 – Text and forecasting", [12, 13, 14, 15, 16]),
                   ("Part 4 – Ranking, operations, conclusions", [17, 18, 19, 20, 21, 22, 23]),
                   ("Backup", [24, 25, 26, 27, 28])])
# python-pptx links the notes master but does not list it in presentation.xml; Apple's
# viewers (Quick Look, Keynote, iOS Files) refuse the file without this list.
pres_el = prs.part._element
if pres_el.find(qn("p:notesMasterIdLst")) is None:
    nm_rid = [r.rId for r in prs.part.rels.values() if r.reltype.endswith("/notesMaster")][0]
    nm_lst = etree.Element(qn("p:notesMasterIdLst"))
    etree.SubElement(nm_lst, qn("p:notesMasterId")).set(qn("r:id"), nm_rid)
    pres_el.find(qn("p:sldMasterIdLst")).addnext(nm_lst)
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
prs.save(OUT)
if LOG_PATH:
    with open(LOG_PATH, "w") as f:
        json.dump(LOG, f)
print("saved", OUT, "slides:", len(prs.slides))
