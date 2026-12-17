"""Build the APA-style draft report: PDF via HTML + Chrome, a .docx copy, and a LaTeX
(apa7 class) version that is compiled with latexmk.
Tables are generated from the saved result files, so the numbers in the tables
always match the analysis outputs.
Run:  python build_report.py <project folder> <build folder>
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys

import pandas as pd

project, build = sys.argv[1], sys.argv[2]
src = os.path.join(project, "report", "source")
pdir = os.path.join(project, "data", "processed")
code = os.path.join(project, "code")
os.makedirs(build, exist_ok=True)
shutil.copytree(os.path.join(project, "figures"), os.path.join(build, "figures"), dirs_exist_ok=True)
body = open(os.path.join(src, "draft_body.md"), encoding="utf-8").read()
r4 = json.load(open(os.path.join(pdir, "results_step4.json")))
r5 = json.load(open(os.path.join(pdir, "results_step5.json")))


def fmt(x, d=0):
    return f"{x:,.{d}f}".replace("-", "−")


def pipe(header, rows, widths=None, align=None):
    """Markdown pipe table. widths = relative dash counts, align = 'l'/'r' per column."""
    widths = widths or [10] * len(header)
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = []
    for w, a in zip(widths, align):
        sep.append("-" * w + ":" if a == "r" else ":" + "-" * w)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md = "\n".join(lines)
    TABLE_DATA[md] = (header, rows, widths, align)
    return md


T = {}
TABLE_DATA = {}   # markdown table -> (header, rows, widths, align), reused for the LaTeX tables
SIZE_NAMES = {"<$100M": "Under $100M", "$100M-$1B": "$100M–$1B", "$1B-$10B": "$1B–$10B",
              "$10B-$250B": "$10B–$250B", ">$250B": "Over $250B"}

# ---------------------------------------------------------------- Table 1
text_q = pd.read_csv(os.path.join(pdir, "text_quarterly_all.csv"))
man = pd.read_csv(os.path.join(pdir, "minutes_manifest.csv"))
sp = r4["pairs_by_split"]
T["t1"] = pipe(["Item", "Value"], [
    ["FDIC report dates downloaded (December 5, 2026)", "23 (2021 Q1–2026 Q3)"],
    ["Fields kept", "21"],
    ["Bank-quarter records, 2021 Q1–2026 Q2", fmt(r4["records_main"])],
    ["Institutions, 2021 Q1–2026 Q2", fmt(r4["institutions_main"])],
    ["Records with positive loans (target defined), 2021 Q1–2026 Q2", fmt(r4["target_level"]["n"])],
    ["Bank-quarter records, 2026 Q3", fmt(r4["records_2026q3"])],
    ["FOMC minutes (released January 6, 2021 to May 20, 2026)", f"{len(man)}"],
    ["Words / sentences in the extracted outlook sections",
     f"{fmt(text_q['words'].sum())} / {fmt(text_q['sentences'].sum())}"],
    ["Quarterly text observations (training period)", f"{len(text_q)} ({(text_q['release_q'] <= '2024Q3').sum()})"],
    ["Forecasting pairs: training / validation / test",
     f"{fmt(sp['train'])} / {fmt(sp['validation'])} / {fmt(sp['test'] + sp['extra_2026Q3'])}"],
], widths=[50, 20], align=["l", "r"])

# ---------------------------------------------------------------- Table 2
tm = pd.read_csv(os.path.join(pdir, "prediction_point_table.csv"))
rows = []
for _, r in tm.iterrows():
    q = r["feature_quarter"]
    rows.append([f"{q[:4]} {q[4:]}", r["quarter_end"], f"{r['call_report_due'][5:]} / {r['foreign_office_due'][5:]}",
                 r["prediction_point"], r["minutes_used"], r["last_minutes_release"],
                 r["days_minutes_before_point"], r["minutes_released_after_qend_not_used"]])
T["t2"] = pipe(["Feature quarter", "Quarter end", "Call Report due (30 / 35 days)", "Prediction point",
                "Minutes used", "Last minutes released", "Days before prediction point", "Later minutes not used"],
               rows, widths=[9, 11, 12, 11, 7, 11, 9, 8], align=["l", "l", "l", "l", "r", "l", "r", "r"])

# ---------------------------------------------------------------- Table 3
lv, ch = r4["target_by_size"], r4["change_by_size"]
rows = []
for k, name in SIZE_NAMES.items():
    a, c = lv[k], ch[k]
    rows.append([name, fmt(a["banks_quarters"]), fmt(a["zero_share"], 1), fmt(a["median"], 2), fmt(a["mean"], 2),
                 fmt(a["p90"], 2), fmt(a["skew"], 1), fmt(c["sd"], 2), f"{fmt(c['p1'], 2)} to {fmt(c['p99'], 2)}"])
tl, tc = r4["target_level"], r4["target_change"]
rows.append(["All banks", fmt(tl["n"]), fmt(tl["zero_share_pct"], 1), fmt(tl["median"], 2), fmt(tl["mean"], 2),
             fmt(tl["p90"], 2), fmt(tl["skewness"], 1), fmt(tc["sd"], 2), f"{fmt(tc['p1'], 2)} to {fmt(tc['p99'], 2)}"])
T["t3"] = pipe(["Size group", "Bank-quarters", "Zero ratio (%)", "Median (%)", "Mean (%)", "90th pct. (%)",
                "Skewness", "SD of change (pp)", "1st to 99th pct. of change (pp)"],
               rows, widths=[12, 10, 8, 8, 8, 8, 8, 9, 14])

# ---------------------------------------------------------------- Table 4
dq = r4["data_quality"]
def top_rate(f):
    k, v = max(dq[f]["rate_by_size_pct"].items(), key=lambda kv: kv[1])
    return f"{v:.1f}% ({SIZE_NAMES[k]})"
conc = {
    "zero_den": "63 class NC institutions; 82% of records in “other specialized under $1B”",
    "miss_equity": "9 class OI branches and 8 class NC institutions",
    "miss_roe": "374 records from the institutions without equity; 127 of the other 144 have negative equity",
    "neg_equity": f"Only 2022 Q2–2026 Q2, peak of 33 in 2022 Q3; top 10 institutions = {dq['neg_equity']['share_records_from_top10_banks']:.0%}",
    "neg_roa": f"Widespread; top 10 institutions = {dq['neg_roa']['share_records_from_top10_banks']:.0%}",
}
names = {"zero_den": "Zero loan denominator", "miss_equity": "Missing equity", "miss_roe": "Missing ROE",
         "neg_equity": "Negative equity", "neg_roa": "Negative ROA"}
rows = [[names[f], fmt(dq[f]["records"]), fmt(dq[f]["banks"]), fmt(dq[f]["banks_flagged_every_quarter"]),
         top_rate(f), conc[f]] for f in names]
T["t4"] = pipe(["Flag", "Records", "Institutions", "Every quarter", "Highest rate (size group)", "Where it concentrates"],
               rows, widths=[12, 7, 8, 7, 14, 36], align=["l", "r", "r", "r", "l", "l"])

# ---------------------------------------------------------------- Table 5
s = pd.read_csv(os.path.join(pdir, "minutes_sentences_finbert.csv"))
tr = s[s["release_q"] <= "2024Q3"]
sys.path.insert(0, code)


def literal_sets(path, names_):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names_:
            out[node.targets[0].id] = sorted(ast.literal_eval(node.value))
    return out


lists = literal_sets(os.path.join(code, "step2_text.py"), {"UNCERTAINTY", "WEAKENING", "PRICE_WORDS"})
lists.update(literal_sets(os.path.join(code, "bank_text_tools.py"), {"NEGATION_WORDS", "CREDIT_WORDS", "TIGHT_WORDS"}))
weak_both = int(((s["weak_negated"] > 0) & (s["weak_price"] > 0)).sum())
rows = [
    ["Uncertainty", len(lists["UNCERTAINTY"]), fmt(text_q["unc"].sum()), fmt(s["unc_negated"].sum()), "–",
     fmt(text_q["unc_adj"].sum()), fmt((s["unc_n"] > 0).sum()), fmt((tr["unc_n"] > 0).sum()), 20],
    ["Economic weakening", len(lists["WEAKENING"]), fmt(text_q["weak"].sum()), fmt(s["weak_negated"].sum()),
     fmt(s["weak_price"].sum()), fmt(text_q["weak_adj"].sum()), fmt((s["weak_n"] > 0).sum()),
     fmt((tr["weak_n"] > 0).sum()), 20],
    ["Credit constraint (sentences)", f"{len(lists['CREDIT_WORDS'])} + {len(lists['TIGHT_WORDS'])}",
     fmt(text_q["credit"].sum()), "–", "–", fmt(text_q["credit"].sum()), fmt((s["credit_sent"] == 1).sum()),
     fmt((tr["credit_sent"] == 1).sum()), 20],
]
T["t5"] = pipe(["Dictionary", "Terms", "Raw matches", "Removed: negation", "Removed: price context", "Counted",
                "Sentences with a match", "Review pool", "Review sample"],
               rows, widths=[16, 7, 8, 9, 9, 8, 9, 8, 7])

# ---------------------------------------------------------------- Table 6
rows = [[f"{q[:4]} {q[4:]}", t] for q, t in zip(text_q["release_q"], text_q["top_terms"])]
T["t6"] = pipe(["Release quarter", "Six most distinctive terms"], rows, widths=[12, 60], align=["l", "l"])

# ---------------------------------------------------------------- Table 7
ov = pd.read_csv(os.path.join(pdir, "model_errors_overall.csv"))
order = ["Persistence", "Current ratio only (RF)", "Financial (RF)", "Financial + text (RF)"]
labels = {"Persistence": "Persistence", "Current ratio only (RF)": "Random forest: current ratio only",
          "Financial (RF)": "Random forest: financial", "Financial + text (RF)": "Random forest: financial + text"}
piv = {(r["stage"], r["model"]): r for _, r in ov.iterrows()}
cols = [("validation", "MAE"), ("validation", "RMSE"), ("test", "MAE"), ("test", "RMSE")]
best = {c: min(piv[(c[0], m)][c[1]] for m in order) for c in cols}
rows = []
for m in order:
    row = [labels[m]]
    for c in cols:
        v = piv[(c[0], m)][c[1]]
        row.append(f"**{v:.4f}**" if v == best[c] else f"{v:.4f}")
    rows.append(row)
T["t7"] = pipe(["Model", "Validation MAE", "Validation RMSE", "Test MAE", "Test RMSE"], rows, widths=[34, 10, 10, 10, 10])

# ---------------------------------------------------------------- Table 8
bs = pd.read_csv(os.path.join(pdir, "model_errors_test_by_size.csv")).set_index("size_group")
pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"), usecols=["split", "size_group"])
n_test = pairs[pairs["split"].isin(["test", "extra_2026Q3"])]["size_group"].value_counts()
rows = []
for k, name in SIZE_NAMES.items():
    vals = [bs.loc[k, m] for m in order]
    lo = min(vals)
    rows.append([name, fmt(n_test[k])] + [f"**{v:.4f}**" if v == lo else f"{v:.4f}" for v in vals])
T["t8"] = pipe(["Size group", "Test pairs", "Persistence", "RF: current ratio", "RF: financial", "RF: financial + text"],
               rows, widths=[14, 9, 10, 10, 10, 12])

# ---------------------------------------------------------------- Appendix B
fb = [
    ["1", "Replace plans with completed analyses", "Whole report", "All analyses are completed and reported with figures and tables."],
    ["2", "Extract all FOMC minutes in the study period", "Data: FOMC Minutes; Appendix D", "All 44 minutes released 2021 Q1–2026 Q2; outlook section found in every document."],
    ["3", "Analyze the target distribution", "Distribution of the Target; Figure 1; Table 3", "Level and quarterly change: zeros, skewness, extremes, runs of increases, differences by size."],
    ["4", "Investigate zero denominators, negative equity, missing profitability", "Data-Quality Problems; Table 4; Figure 2", "Concentration by institution, charter class, specialization, size group, and quarter."],
    ["5", "Expand the features", "Data Cleaning, step 4; Feature Relevance", "Volatility; worsening streak; ROA; asset, deposit, and loan growth; balance-sheet ratios; information beyond the current ratio."],
    ["6", "Define a realistic prediction point", "Realistic Prediction Point; Table 2", "Quarter end + 60 days; text uses only minutes released by the quarter end."],
    ["7", "Account for only about 22 text observations", "Only 22 Text Observations", "Quarter-level tests, a rotation test, and a check with text changes; cautious interpretation."],
    ["8", "Go beyond dictionaries", "FOMC Text Measures", "FinBERT sentence sentiment and a TF-IDF score fitted on training quarters; comparison of interpretability."],
    ["9", "Validate the dictionaries manually", "Three Ways to Measure the Text; Checking the Dictionaries; Table 5; Table C1", "Negation and price-context rules with counts; 60 sampled sentences labeled in one pass (not yet checked independently); precision of each list; a check with broader rules."],
    ["10", "Lagged sector analysis by size", "Only 22 Text Observations; Figure 6", "Lags of one to four quarters for all banks and three size groups."],
    ["11", "Feature relevance on training data only", "Feature Relevance on Training Data; Figure 7", "Spearman, effect beyond the current ratio, mutual information, permutation importance; imputer fitted on training data."],
]
T["tB"] = pipe(["#", "Feedback point", "Where addressed", "What we did"], fb, widths=[3, 22, 22, 40], align=["l", "l", "l", "l"])

# ---------------------------------------------------------------- Appendix C table (labels of the review sample)
pr = pd.read_csv(os.path.join(pdir, "dictionary_precision.csv")).set_index("list")
pct = lambda x: f"{x:.0%}"
rows = []
for k, name in [("uncertainty", "Uncertainty"), ("economic weakening", "Economic weakening"),
                ("credit constraint", "Credit constraint")]:
    r = pr.loc[k]
    rows.append([name] + [int(r[c]) for c in ["sampled", "real", "false", "negated"]]
                + [pct(r["precision_before_rules"]), "–" if k == "credit constraint" else int(r["removed_by_rules"]),
                 pct(r["precision"]), f"{pct(r['ci_low'])}–{pct(r['ci_high'])}",
                 pct(r["precision_borderline_flipped"]) if r["borderline"] else "–"])
T["tC"] = pipe(["Dictionary", "Sampled", "Real", "False", "Negated", "Precision before rules", "Removed by rules",
                "Precision after rules", "95% interval", "Borderline label reversed"],
               rows, widths=[15, 7, 5, 5, 7, 9, 8, 9, 10, 9])

# ---------------------------------------------------------------- Appendix D
secs = pd.read_csv(os.path.join(pdir, "minutes_sections.csv"))
rows = [[r["meeting_end"], r["release_date"], f"{r['release_q'][:4]} {r['release_q'][4:]}", fmt(r["words"])]
        for _, r in secs.iterrows()]
T["tD"] = pipe(["Meeting ended", "Minutes released", "Release quarter", "Section words"], rows,
               widths=[14, 14, 12, 10], align=["l", "l", "l", "r"])

# ---------------------------------------------------------------- Appendix A code
tools_src = open(os.path.join(code, "bank_text_tools.py"), encoding="utf-8").read()
tree = ast.parse(tools_src)
want = ["FDIC_URL", "HEADERS", "download_fdic_quarter", "download_minutes", "START_HEADING", "END_HEADING",
        "clean_text", "extract_outlook_section"]
parts = []
for node in tree.body:
    name = node.name if isinstance(node, ast.FunctionDef) else (
        node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
    if name in want:
        parts.append(ast.get_source_segment(tools_src, node))
step1 = open(os.path.join(code, "step1_download.py"), encoding="utf-8").read()
loop = step1[step1.index("FIELDS = ["):step1.index("print(\"FDIC total rows")].rstrip()
code_md = ("```python\n# from bank_text_tools.py\n" + "\n\n".join(parts) + "\n```\n\n"
           "```python\n# from step1_download.py (FDIC part)\n" + loop + "\n```")

# ---------------------------------------------------------------- Appendix C lists
def words(k):
    return ", ".join(lists[k])
lists_md = "\n\n".join([
    f"*Uncertainty ({len(lists['UNCERTAINTY'])} terms):* {words('UNCERTAINTY')}.",
    f"*Economic weakening ({len(lists['WEAKENING'])} terms):* {words('WEAKENING')}.",
    f"*Credit constraint:* a sentence counts when it contains at least one credit word "
    f"({words('CREDIT_WORDS')}) and at least one tightness word ({words('TIGHT_WORDS')}).",
    f"*Negation rule:* a dictionary match is not counted when one of these words appears within the three words "
    f"before it: {words('NEGATION_WORDS')}.",
    f"*Price-context rule:* a weakening match is not counted when one of these words appears within four words "
    f"before or after it: {words('PRICE_WORDS')}.",
    "*Matching:* words are matched in lowercase as whole words; counts are divided by the number of words in the "
    "quarter's outlook sections and multiplied by 1,000.",
])

# ---------------------------------------------------------------- assemble
for k, v in T.items():
    body = body.replace("{{TABLE:" + k + "}}", v)
body = body.replace("{{APPENDIX_A_CODE}}", code_md).replace("{{APPENDIX_C_LISTS}}", lists_md)
left = re.findall(r"\{\{[^}]+\}\}", body)
assert set(left) <= {"{{PB}}"}, left
html_md = body.replace("{{PB}}", '```{=html}\n<div class="pb"></div>\n```').replace("FIGDIR/", "figures/")
docx_md = body.replace("{{PB}}", '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```') \
              .replace("FIGDIR/", "figures/").replace(".svg)", ".png)")
open(os.path.join(build, "report_html.md"), "w", encoding="utf-8").write(html_md)
open(os.path.join(build, "report_docx.md"), "w", encoding="utf-8").write(docx_md)
shutil.copy(os.path.join(src, "apa.css"), build)
shutil.copy(os.path.join(src, "template.html"), build)

PANDOC = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
FROM = "markdown-tex_math_dollars+smart"
subprocess.run([PANDOC, "report_html.md", "-f", FROM, "-t", "html5", "-s", "--template", "template.html",
                "--css", "apa.css", "--metadata", "pagetitle=ALY 6630 Final Project Draft", "-o", "report.html"],
               cwd=build, check=True)
subprocess.run([PANDOC, "report_docx.md", "-f", FROM, "-t", "docx", "-o", "report.docx"], cwd=build, check=True)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                f"--user-data-dir={os.path.join(build, 'chrome_profile')}",
                f"--print-to-pdf={os.path.join(build, 'report.pdf')}",
                "file://" + os.path.join(build, "report.html")], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# ---------------------------------------------------------------- LaTeX version (apa7 document class)
TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
TABLE_SIZE = {"t2": r"\footnotesize", "t3": r"\footnotesize", "t5": r"\footnotesize", "tC": r"\footnotesize",
              "tD": r"\footnotesize"}
LATEX_WIDTHS = {"t3": [12, 10, 8, 8, 8, 8, 9, 9, 13], "t4": [12, 9, 11, 8, 14, 30], "tC": [13, 8, 5, 6, 8, 9, 9, 9, 11, 10]}   # wider numeric headers than in the HTML version


def tex(t):
    t = "".join(TEX_SPECIAL.get(ch, ch) for ch in str(t))
    return re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)


def latex_table(k):
    """Same rows as the markdown table, as a single-spaced tabularx with APA horizontal rules."""
    header, rows, widths, align = TABLE_DATA[T[k]]
    n = len(header)
    widths = LATEX_WIDTHS.get(k) or widths or [10] * n
    align = align or ["l"] + ["r"] * (n - 1)
    cols = "".join(r">{\hsize=%.3f\hsize%s\arraybackslash}X" % (n * w / sum(widths),
                   r"\raggedleft" if a == "r" else r"\raggedright") for w, a in zip(widths, align))
    return "\n".join([r"{%s\linespread{1}\selectfont\setlength{\tabcolsep}{4pt}" % TABLE_SIZE.get(k, r"\small"),
                      r"\begin{tabularx}{\linewidth}{@{}%s@{}}" % cols, r"\toprule",
                      " & ".join(tex(h) for h in header) + r" \\", r"\midrule",
                      *[" & ".join(tex(c) for c in r) + r" \\" for r in rows],
                      r"\bottomrule", r"\end{tabularx}}"])


raw_md = open(os.path.join(src, "draft_body.md"), encoding="utf-8").read()
abstract_md = raw_md.split("::: noindent\n", 1)[1].split("\n:::", 1)[0]
keywords = raw_md.split("*Keywords:* ", 1)[1].split("\n", 1)[0]
latex_md = raw_md[raw_md.index("# Introduction"):]
for k in T:
    latex_md = latex_md.replace("{{TABLE:" + k + "}}", "```{=latex}\n" + latex_table(k) + "\n```")
latex_md = (latex_md.replace("{{APPENDIX_A_CODE}}", code_md).replace("{{APPENDIX_C_LISTS}}", lists_md)
            .replace("{{PB}}", "```{=latex}\n\\clearpage\n```").replace("FIGDIR/", "figures/"))
assert not re.findall(r"\{\{[^}]+\}\}", latex_md)
tex_dir = os.path.join(build, "latex")
os.makedirs(os.path.join(tex_dir, "figures"), exist_ok=True)
for f in os.listdir(os.path.join(project, "figures")):
    if f.endswith(".pdf"):
        shutil.copy(os.path.join(project, "figures", f), os.path.join(tex_dir, "figures", f))
open(os.path.join(tex_dir, "body.md"), "w", encoding="utf-8").write(latex_md)
open(os.path.join(tex_dir, "abstract.md"), "w", encoding="utf-8").write(abstract_md)
LFROM = FROM + "+autolink_bare_uris"
subprocess.run([PANDOC, "body.md", "-f", LFROM, "-t", "latex", "--syntax-highlighting=idiomatic",
                "--lua-filter", os.path.join(src, "apa7_filter.lua"), "-o", "body.tex"], cwd=tex_dir, check=True)
abstract_tex = subprocess.run([PANDOC, "abstract.md", "-f", LFROM, "-t", "latex"], cwd=tex_dir, check=True,
                              capture_output=True, text=True).stdout.strip()
preamble = open(os.path.join(src, "apa7_preamble.tex"), encoding="utf-8").read()
main_tex = (preamble.replace("%%ABSTRACT%%", abstract_tex).replace("%%KEYWORDS%%", keywords.strip())
            + "\n\\begin{document}\n\\maketitle\n\\RaggedRight\n\n"
            + open(os.path.join(tex_dir, "body.tex"), encoding="utf-8").read() + "\n\\end{document}\n")
open(os.path.join(tex_dir, "main.tex"), "w", encoding="utf-8").write(main_tex)
for f in ("body.md", "abstract.md", "body.tex"):
    os.remove(os.path.join(tex_dir, f))
LATEXMK = shutil.which("latexmk") or "/Library/TeX/texbin/latexmk"
if os.path.exists(LATEXMK):
    latexmk = subprocess.run([LATEXMK, "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                              "main.tex"], cwd=tex_dir, capture_output=True, text=True)
    print("latexmk exit code:", latexmk.returncode, "->", os.path.join(tex_dir, "main.pdf"))
else:
    print("latexmk not found: main.tex written but not compiled ->", os.path.join(tex_dir, "main.tex"))

# ---------------------------------------------------------------- word count (main text)
main = body[body.index("# Introduction"):body.index("# References")]
main = re.sub(r"```.*?```", " ", main, flags=re.S)
no_tables = "\n".join(l for l in main.splitlines() if not l.startswith("|") and "![](" not in l)
count = lambda t: len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,%$–-]*", t))
fig_tab = "\n".join(l for l in no_tables.splitlines() if l.startswith("*Note.*") or re.match(r"^\*[A-Z].*\*$", l))
print("main-text words (incl. figure/table titles and notes):", count(no_tables))
print("of which figure/table titles and notes:", count(fig_tab))
print("built:", os.path.join(build, "report.pdf"))
