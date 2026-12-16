"""Step 13: draw the data pipeline used in this project.
  (a) the data layers (Bronze = raw downloads, Silver = cleaned tables, Gold = modeling
      tables, then the outputs that analysts use), naming the real files in each layer;
  (b) the order of the analysis scripts as a directed acyclic graph (DAG): an arrow means
      that a script reads a file that the earlier script writes.
The edges below were checked against the files each script reads and writes.
Run:  python step13_pipeline_diagram.py <project folder>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

LAYERS = [
    ("Sources (downloaded live)", "#5b5b5b", [
        "FDIC BankFind REST API\napi.fdic.gov/banks/financials\n23 report dates, paged 10,000 rows",
        "Federal Reserve website\n44 FOMC minutes (HTML)\nJan 2021 – Jun 2026",
        "FRED CSV endpoint\n5 series: UNRATE, GDPC1,\nFEDFUNDS, T10Y2Y, BAA10Y"]),
    ("Bronze: raw, unchanged", "#a0522d", [
        "data/fdic_raw/\nfdic_panel_2021Q1_2026Q3.csv\n107,268 bank-quarters, 21 fields",
        "data/minutes_raw/*.htm\n+ minutes_manifest.csv\n(SHA-256 of every page)",
        "data/macro_raw/*.csv\nmonthly / daily / quarterly"]),
    ("Silver: cleaned, standardized", "#7f8c8d", [
        "fdic_panel_clean.parquet\ndates → quarters; zero-loan\nratios → missing (2,004)",
        "minutes_section_text.csv\nminutes_sentences.csv\n3,223 sentences, outlook section",
        "macro quarterly averages\n(+ unemployment change,\nannualized GDP growth)"]),
    ("Gold: modeling tables", "#b8860b", [
        "bank_pairs_with_features.csv\n100,162 bank pairs, 12 features\ntrain / validation / test by time",
        "text_quarterly_all.csv\n22 quarters × dictionary,\nFinBERT, TF-IDF measures",
        "sector_ratio_by_group.csv\nall banks + 3 size groups"]),
    ("Outputs for analysts", "#1f4e79", [
        "Watchlist scores\nclassifier_scores_test.csv\n(top banks per quarter)",
        "Report tables & figures\nresults_step*.json\nbacktest_by_quarter.csv",
        "Interactive dashboard\ndashboard/index.html"]),
]

STEPS = {  # name: (x, y, label); x = dependency depth, so every arrow points right
    "s1": (0, 3.2, "step1\ndownload FDIC\n+ minutes"), "s1b": (0, 0.35, "step1b\ndownload FRED"),
    "s2": (1.6, 4.6, "step2\nclean text,\ndictionaries"), "s4": (1.6, 2.4, "step4\nclean panel,\nfeatures, EDA"),
    "s3": (3.2, 4.6, "step3\nFinBERT,\nTF-IDF"), "s7": (3.2, 1.8, "step7\nprep checks,\nimputation, outliers"),
    "s3b": (4.8, 5.55, "step3b\nlabel check"), "s3c": (4.8, 4.6, "step3c\nreview packets"),
    "s5": (4.8, 3.5, "step5\ntiming, lags,\nrelevance"), "s8": (4.8, 1.4, "step8\nmodels, ranking\n(~40 min)"),
    "s9": (4.8, 0.35, "step9\ntext vs macro"), "s14": (4.8, 2.45, "step14\nbacktest,\nsubgroups"),
    "s3d": (6.4, 4.6, "step3d\nscore human\nreview"), "s5b": (6.4, 3.75, "step5b\nlag robustness"),
    "s6": (6.4, 2.9, "step6\nfigures"), "s11": (6.4, 2.05, "step11\nfoundational\nEDA"),
    "s10": (6.4, 1.2, "step10\nbootstrap,\nfigures"), "s12": (6.4, 0.35, "step12\nthreshold,\ndrift"),
    "rep": (8.1, 2.5, "report,\ndashboard,\nslides"),
}
EDGES = [("s1", "s2"), ("s2", "s3"), ("s3", "s3b"), ("s3", "s3c"), ("s3c", "s3d"), ("s1", "s4"),
         ("s4", "s5"), ("s3", "s5"), ("s5", "s5b"), ("s5", "s6"), ("s4", "s7"), ("s7", "s8"), ("s3", "s8"),
         ("s1b", "s8"), ("s3", "s9"), ("s4", "s9"), ("s1b", "s9"), ("s8", "s10"), ("s7", "s11"), ("s8", "s11"),
         ("s5", "s11"), ("s8", "s12"), ("s10", "rep"), ("s11", "rep"), ("s12", "rep"), ("s6", "rep"),
         ("s9", "rep"), ("s3d", "rep"), ("s5b", "rep"),
         ("s4", "s3b"), ("s4", "s14"), ("s3", "s14"), ("s1b", "s14"), ("s14", "rep")]


def box(ax, x, y, w, h, text, color, fs=8.5, text_color="black", fill="white"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=color, lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=text_color)


def medallion(fdir):
    fig, ax = plt.subplots(figsize=(15, 6.2))
    w, h = 2.55, 1.2
    for i, (title, color, items) in enumerate(LAYERS):
        x = i * 3.0
        ax.add_patch(FancyBboxPatch((x - 1.42, -0.55), 2.84, 4.65, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=color, ec="none", alpha=0.12))
        ax.text(x, 3.85, title, ha="center", va="center", fontsize=11, fontweight="bold", color=color)
        for j, t in enumerate(items):
            y = 2.9 - j * 1.45
            box(ax, x, y, w, h, t, color)
            if i > 0:
                ax.add_patch(FancyArrowPatch((x - 3.0 + w / 2, y), (x - w / 2, y), arrowstyle="-|>",
                                             mutation_scale=12, color="#555", lw=1.1))
    ax.text(6.0, -0.85, "Bronze keeps the downloads exactly as received, so every later table can be rebuilt; "
            "Silver fixes types and errors; Gold holds one row per prediction, with features built only from earlier quarters.",
            ha="center", fontsize=9, color="#333")
    ax.set_xlim(-1.6, 13.6)
    ax.set_ylim(-1.1, 4.2)
    ax.axis("off")
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(fdir, f"fig_pipeline_medallion.{ext}"))
    fig.savefig(os.path.join(fdir, "fig_pipeline_medallion.png"), dpi=200)
    plt.close(fig)


def dag(fdir):
    fig, ax = plt.subplots(figsize=(15, 6.4))
    w, h = 1.3, 0.7
    groups = {"s1": "#a0522d", "s1b": "#a0522d", "s2": "#7f8c8d", "s3": "#7f8c8d", "s3b": "#7f8c8d", "s3c": "#7f8c8d",
              "s3d": "#7f8c8d", "s4": "#b8860b", "rep": "#1f4e79"}
    for a, b in EDGES:
        (x1, y1, _), (x2, y2, _) = STEPS[a], STEPS[b]
        ax.add_patch(FancyArrowPatch((x1 + w / 2, y1), (x2 - w / 2, y2), arrowstyle="-|>", mutation_scale=10,
                                     color="#888", lw=0.9, connectionstyle="arc3,rad=0.05", shrinkA=2, shrinkB=2))
    for k, (x, y, lab) in STEPS.items():
        new = k in ("s3d", "s11", "s12", "s14")
        box(ax, x, y, w, h, lab, groups.get(k, "#555"), fs=8, fill="#fff4e0" if new else "white")
    ax.text(-0.65, 6.3, "Each arrow: the later script reads a file the earlier one writes. Boxes with no path between them "
            "can run in parallel (e.g. step 2 and step 4).\nShaded boxes were added for the final submission.",
            fontsize=9, color="#333", va="center")
    ax.set_xlim(-0.8, 8.9)
    ax.set_ylim(-0.2, 6.6)
    ax.axis("off")
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(fdir, f"fig_pipeline_dag.{ext}"))
    fig.savefig(os.path.join(fdir, "fig_pipeline_dag.png"), dpi=200)
    plt.close(fig)


def check_acyclic():
    """A DAG has no cycles: visiting the steps in dependency order must reach all of them."""
    indeg = {k: 0 for k in STEPS}
    for _, b in EDGES:
        indeg[b] += 1
    ready = [k for k, d in indeg.items() if d == 0]
    seen = 0
    while ready:
        k = ready.pop()
        seen += 1
        for a, b in EDGES:
            if a == k:
                indeg[b] -= 1
                if indeg[b] == 0:
                    ready.append(b)
    assert seen == len(STEPS), "the step graph has a cycle"


if __name__ == "__main__":
    check_acyclic()
    fdir = os.path.join(sys.argv[1], "figures")
    medallion(fdir)
    dag(fdir)
    print("saved fig_pipeline_medallion and fig_pipeline_dag")
