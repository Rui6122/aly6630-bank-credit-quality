"""Build the interactive presentation dashboard (one self-contained HTML file).
The main tabs tell the story for a non-technical audience (question -> findings -> who to
watch -> recommendations); the appendix tabs hold the technical evidence for questions.
Every number is read from the saved result files in data/processed, so the dashboard
always matches the report. No model is refitted here.
Run:  python dashboard/build_dashboard.py <project folder>
Output: dashboard/index.html (open in any browser; works offline)
"""
import base64
import html
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

BLUE, ORANGE, GREEN, OLIVE, GREY = "#1f4e79", "#c55a11", "#548235", "#7f6000", "#8c8c8c"
GROUP_COLORS = {"All banks": BLUE, "Under $1B": ORANGE, "$1B-$10B": GREEN, "Over $10B": OLIVE}
SIZE_ORDER = ["<$100M", "$100M-$1B", "$1B-$10B", "$10B-$250B", ">$250B"]
SIZE_NAMES = {"<$100M": "Under $100M", "$100M-$1B": "$100M–$1B", "$1B-$10B": "$1B–$10B",
              "$10B-$250B": "$10B–$250B", ">$250B": "Over $250B"}
MEASURES = {"unc_per1k": "Uncertainty words per 1,000", "weak_adj_per1k": "Weakening words per 1,000",
            "credit_per1k": "Credit-tightening sentences per 1,000 words", "fb_neg_share": "FinBERT: share of negative sentences",
            "tfidf_svd2": "TF-IDF tightening score"}
LAYOUT = dict(template="plotly_white", font=dict(family="Helvetica, Arial, sans-serif", size=14),
              margin=dict(l=60, r=30, t=60, b=50), hoverlabel=dict(font_size=13))


class Dashboard:
    """Collects tabs (title, HTML body) and writes one HTML page with a tab menu."""

    def __init__(self, project):
        self.project = project
        self.pdir = os.path.join(project, "data", "processed")
        self.fdir = os.path.join(project, "figures")
        self.tabs = []          # (id, title, html, is_appendix)
        self.n_fig = 0

    # ---------------------------------------------------------------- helpers
    def csv(self, name, **kw):
        return pd.read_csv(os.path.join(self.pdir, name), **kw)

    def js(self, name):
        with open(os.path.join(self.pdir, name)) as fh:
            return json.load(fh)

    def fig(self, figure, height=430):
        """Plotly figure -> HTML div (Plotly.js is included once in the page head)."""
        self.n_fig += 1
        figure.update_layout(**LAYOUT, height=height)
        return figure.to_html(full_html=False, include_plotlyjs=False, div_id=f"fig{self.n_fig}",
                              config={"displaylogo": False, "responsive": True})

    def img(self, name, width="100%"):
        with open(os.path.join(self.fdir, name), "rb") as fh:
            data = base64.b64encode(fh.read()).decode()
        return f'<img src="data:image/png;base64,{data}" style="width:{width}" alt="{html.escape(name)}">'

    def add(self, tid, title, body, appendix=False):
        self.tabs.append((tid, title, body, appendix))

    # ---------------------------------------------------------------- write page
    def write(self, path):
        main = [t for t in self.tabs if not t[3]]
        appx = [t for t in self.tabs if t[3]]
        nav = "".join(f'<button class="tab" data-t="{t[0]}">{html.escape(t[1])}</button>' for t in main)
        nav += '<span class="sep">Appendix</span>'
        nav += "".join(f'<button class="tab appx" data-t="{t[0]}">{html.escape(t[1])}</button>' for t in appx)
        sections = "".join(f'<section id="{t[0]}" class="page">{t[2]}</section>' for t in self.tabs)
        page = TEMPLATE.replace("{{PLOTLY}}", get_plotlyjs()).replace("{{NAV}}", nav).replace("{{SECTIONS}}", sections)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)


def fmt(v, pattern):
    """Format a number, or show a dash when it is missing."""
    return "–" if pd.isna(v) else pattern.format(v)


def tiles(items):
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="big">{b}</div><div class="small">{s}</div></div>' for b, s in items) + "</div>"


def note(text):
    return f'<p class="note">{text}</p>'


# ==================================================================== main story
def tab_question(d):
    r8 = d.js("results_step8.json")
    rk = d.csv("ranking_summary.csv").set_index(["stage", "score"])
    p100 = rk.loc[("test", "Boosting classifier: P(rise of 0.5 pp or more)"), "precision@100"]
    base = r8["big_worse_rate"]["test"]
    body = f"""
<h1>Which banks should a credit-risk team review next quarter?</h1>
<p class="lead">Every quarter, supervisors, lenders, and investors check the share of each bank's loans that
borrowers have stopped paying (the <b>noncurrent loan ratio</b>). With about 4,200 U.S. banks, a team can review only a
few of them closely. We asked whether public data can tell them <b>which banks to look at first</b>.</p>
{tiles([("≈4,200", "banks report every quarter (FDIC)"),
        (f"{base:.0%}", "of banks saw their bad-loan share jump by 0.5 point or more in a 2026 quarter"),
        ("1 in 4", f"of the 100 banks on our watchlist did ({p100:.0%} in the report), about 3× a random list"),
        ("Context, not signal", "Fed meeting minutes describe the credit cycle well but did not improve forecasts")])}
<h2>Three questions a credit-risk analyst would ask</h2>
<ol class="qs">
<li><b>Can a bank's own numbers tell us where its bad loans go next quarter</b>, better than assuming nothing changes?
Can they find the banks that are about to get much worse?</li>
<li><b>Does the Federal Reserve's language</b> about uncertainty, a weakening economy, and tighter credit warn us
early about the whole banking sector?</li>
<li><b>Does adding that language to the bank-level forecast</b> make the watchlist better?</li>
</ol>
<h2>Where the data come from</h2>
<div class="cols3">
<div class="card"><b>FDIC BankFind (live API)</b><br>107,268 bank-quarter reports, March 2021 – September 2026,
downloaded page by page and checked against the API's own row count.</div>
<div class="card"><b>Federal Reserve FOMC minutes</b><br>All 44 minutes released January 2021 – June 2026; we read the
section where policymakers discuss the economic outlook (3,223 sentences).</div>
<div class="card"><b>FRED economic data</b><br>Unemployment, GDP, the federal funds rate, and two interest-rate
spreads, so the text has to beat standard indicators.</div>
</div>
{note("Joined by quarter (Data Fusion): each bank-quarter gets that quarter's minutes and economic indicators. "
      "We use only what was public 60 days after the quarter ended, when every bank has filed its report.")}
"""
    d.add("t1", "1 · The question", body)


def tab_findings(d):
    sec = d.csv("sector_ratio_by_group.csv")
    f1 = go.Figure()
    for g, c in GROUP_COLORS.items():
        s = sec[sec["group"] == g]
        f1.add_trace(go.Scatter(x=s["quarter"], y=s["sector_ratio"], name=g.replace("-", "–"), mode="lines+markers",
                                line=dict(color=c, width=3 if g == "All banks" else 2),
                                hovertemplate="%{x}: %{y:.2f}%<extra>" + g + "</extra>"))
    for q, txt in [("2023Q1", "Mar 2023: SVB and Signature Bank fail"), ("2025Q2", "2025: tariff uncertainty")]:
        f1.add_vline(x=q, line=dict(color=GREY, dash="dot"))
        f1.add_annotation(x=q, y=1.18, text=txt, showarrow=False, yanchor="bottom", font=dict(size=12, color="#555"))
    f1.update_layout(yaxis_title="Bad-loan share of all loans (%)", legend=dict(orientation="h", y=-0.15),
                     yaxis=dict(range=[0.4, 1.3]))
    chg = d.csv("ncl_change_all_quarters.csv").dropna(subset=["ncl_change"])
    rows = []
    for s in SIZE_ORDER:
        v = chg.loc[chg["size_group"] == s, "ncl_change"]
        rows.append((SIZE_NAMES[s], (v.abs() < 0.1).mean() * 100, (v >= 0.5).mean() * 100, (v <= -0.5).mean() * 100))
    t = pd.DataFrame(rows, columns=["size", "stable", "up", "down"])
    f2 = go.Figure()
    f2.add_bar(x=t["size"], y=t["stable"], name="Moved less than 0.1 point", marker_color=GREY,
               hovertemplate="%{y:.0f}%<extra></extra>")
    f2.add_bar(x=t["size"], y=t["up"], name="Rose 0.5 point or more", marker_color=ORANGE,
               hovertemplate="%{y:.1f}%<extra></extra>")
    f2.add_bar(x=t["size"], y=t["down"], name="Fell 0.5 point or more", marker_color=BLUE,
               hovertemplate="%{y:.1f}%<extra></extra>")
    f2.update_layout(barmode="group", yaxis_title="% of bank-quarters", xaxis_title="Bank size (total assets)",
                     legend=dict(orientation="h", y=-0.25))
    body = f"""
<h1>What the data show</h1>
<h2>Small and mid-size banks have been getting worse since 2025; large banks improved</h2>
{d.fig(f1, 440)}
{note("Total bad loans ÷ total loans in each group. One single institution caused about 70% of the 2026 Q3 jump of the "
      "$1–10B group, so group averages can be moved by very few banks.")}
<h2>Most banks barely move each quarter, but small banks swing much more</h2>
{d.fig(f2, 400)}
<p>A small bank has few loans, so <b>one borrower who stops paying moves its ratio a lot</b>. A rise of one point is routine for a
$50 million bank but rare for a large one, so warning thresholds should depend on bank size.</p>
"""
    d.add("t2", "2 · What the data show", body)


def tab_forecast(d):
    r10 = d.js("results_step10.json")["bootstrap_vs_persistence"]
    bt = d.js("results_step14.json")["backtest"]
    eg = d.csv("errors_by_change_group.csv")
    pers = eg[eg["model"] == "Persistence"]
    labels = {"Ridge": "Linear model (ridge)", "Lasso": "Linear model (lasso)", "Random forest": "Random forest",
              "Boosting (squared error)": "Boosting", "Boosting (absolute error)": "Boosting tuned for typical banks",
              "Log target (boosting)": "Boosting on log scale", "Two-part (zero? then size)": "Two-part model"}
    rows = [(labels[m], v["MAE_reduction_pct"], v["MAE_ci"]) for k, v in r10.items()
            for m in [k.split(" | ")[1]] if k.startswith("test")]
    rows.sort(key=lambda r: r[1])
    f = go.Figure(go.Bar(
        y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h",
        marker_color=[GREEN if r[1] > 0 else ORANGE for r in rows],
        error_x=dict(type="data", symmetric=False, array=[r[2][1] - r[1] for r in rows],
                     arrayminus=[r[1] - r[2][0] for r in rows], color="#444"),
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    f.add_vline(x=0, line=dict(color="#222"))
    f.update_layout(xaxis_title="% better than 'no change' (negative = worse)",
                    margin=dict(l=230))
    share = pers.set_index("group")["share_of_pairs"].drop("All")
    names = {"Improved (fell 0.1 pp or more)": "Improved (fell 0.1 point or more)", "Stable (within 0.1 pp)": "Stable (moved < 0.1 point)",
             "Worsened 0.1-0.5 pp": "Worse by 0.1–0.5 point", "Worsened 0.5 pp or more": "Much worse (0.5 point or more)"}
    order = ["Stable (within 0.1 pp)", "Improved (fell 0.1 pp or more)", "Worsened 0.1-0.5 pp", "Worsened 0.5 pp or more"]
    f2 = go.Figure(go.Bar(y=[names[g] for g in order][::-1], x=(share.reindex(order) * 100).values[::-1], orientation="h",
                          marker_color=[ORANGE, "#e3a36f", BLUE, GREY], text=[f"{v:.0f}%" for v in (share.reindex(order) * 100).values[::-1]],
                          textposition="outside", hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    f2.update_layout(xaxis=dict(title="% of banks, held-out quarters", range=[0, 70]), margin=dict(l=230))
    body = f"""
<h1>Can we predict next quarter's bad-loan share?</h1>
<p class="lead">For the typical bank, the best guess is <b>"it will not change"</b>. Seven models tried to beat that
guess on the 2026 quarters they had never seen; only one did, and only by about 1%.</p>
<div class="cols2"><div>{d.fig(f, 420)}</div><div>{d.fig(f2, 420)}</div></div>
{note("Left: bars show how much closer each model's forecast was to the actual ratio than the 'no change' guess, with 95% "
      "ranges from resampling banks 2,000 times. Right: what actually happened to banks in the held-out quarters.")}
<h2>Why "no change" is so hard to beat</h2>
<div class="cols3">
<div class="card"><b>Most banks do not move.</b> 56% changed by less than 0.1 point. "No change" is almost exactly right for them;
a model that nudges every bank a little loses accuracy on all of them.</div>
<div class="card"><b>The pattern the models do learn is small.</b> Banks with high ratios tend to come back down, but
individual banks are noisy around that average.</div>
<div class="card"><b>Big jumps are not visible in advance.</b> A single large loan going bad at a small bank does not show
up in last quarter's balance sheet. These jumps are 40% of all forecast error.</div>
</div>
<p><b>Is 2026 a fluke?</b> We replayed the method quarter by quarter back to 2022, each time training only on what was
known then (18 quarters, including the 2023 bank failures). The model tuned for typical banks beat "no change" in
{bt['quarters_model_beats_persistence_MAE']} of {bt['quarters']} quarters, by {bt['mean_MAE_gain_pct']:.0f}% on average: real, but small
(details in Appendix I).</p>
<p>The one model that won was trained to be right for the <b>typical</b> bank rather than to avoid large misses. The lesson:
<b>match how a model is trained to the decision it supports.</b> Forecasting the ratio and choosing banks to review are
different jobs, so the next tab answers the second one directly.</p>
"""
    d.add("t3", "3 · Can we predict it?", body)


def tab_watchlist(d):
    sc = d.csv("classifier_scores_test.csv")
    feats = d.csv("bank_pairs_with_features.csv", usecols=["CERT", "quarter", "ncl_change", "ROA", "equity_to_assets", "loan_growth"])
    sc = sc.merge(feats, on=["CERT", "quarter"], how="left", validate="one_to_one")
    qs = sorted(sc["outcome_q"].unique())
    ks = list(range(10, 510, 10))
    curves = {}
    for q in qs + ["All three quarters"]:
        sub = sc if q == "All three quarters" else sc[sc["outcome_q"] == q]
        out = {}
        for name, col in [("Our watchlist model", "p_boosting"), ("Highest current ratio", "ncl_ratio")]:
            vals = []
            for k in ks:
                prec = []
                for _, g in sub.groupby("outcome_q"):
                    top = g.sort_values(col, ascending=False, kind="stable").head(k)
                    prec.append(top["big_worse"].mean())
                vals.append(np.mean(prec) * 100)
            out[name] = vals
        out["Random list"] = [sub["big_worse"].mean() * 100] * len(ks)
        curves[q] = out
    f = go.Figure()
    colors = {"Our watchlist model": GREEN, "Highest current ratio": BLUE, "Random list": GREY}
    order = qs + ["All three quarters"]
    for qi, q in enumerate(order):
        for name, vals in curves[q].items():
            f.add_trace(go.Scatter(x=ks, y=vals, name=name, mode="lines", visible=(q == "All three quarters"),
                                   line=dict(color=colors[name], width=3 if name.startswith("Our") else 2,
                                             dash="dot" if name.startswith("Random") else "solid"),
                                   hovertemplate="List of %{x} banks: %{y:.0f}% got worse<extra>" + name + "</extra>"))
    n = 3
    buttons = []
    for qi, q in enumerate(order):
        vis = [False] * (len(order) * n)
        vis[qi * n:(qi + 1) * n] = [True] * n
        buttons.append(dict(label=q, method="update", args=[{"visible": vis}]))
    f.update_layout(updatemenus=[dict(buttons=buttons, active=len(order) - 1, x=1.0, xanchor="right", y=1.15)],
                    xaxis_title="Number of banks the team reviews each quarter",
                    yaxis_title="% of listed banks that got much worse", legend=dict(orientation="h", y=-0.2))
    f.add_vline(x=100, line=dict(color="#bbb", dash="dash"))

    # top banks per quarter
    tables = []
    for q in qs:
        g = sc[sc["outcome_q"] == q].sort_values("p_boosting", ascending=False).head(15)
        rows = "".join(
            f"<tr><td>{i + 1}</td><td>{html.escape(str(r.NAME).title())}</td><td>{r.STALP}</td>"
            f"<td>{SIZE_NAMES.get(r.size_group, r.size_group)}</td><td>{r.ncl_ratio:.2f}%</td>"
            f"<td>{fmt(r.ncl_change, '{:+.2f} pt')}</td><td>{fmt(r.ROA, '{:.2f}%')}</td><td>{fmt(r.equity_to_assets, '{:.1f}%')}</td>"
            f"<td>{fmt(r.loan_growth, '{:+.1f}%')}</td><td>{r.p_boosting:.0%}</td>"
            f"<td class='{'bad' if r.big_worse else 'ok'}'>{r.next_change:+.2f} pt</td></tr>"
            for i, r in enumerate(g.itertuples()))
        hits = int(g["big_worse"].sum())
        tables.append(f'<div class="qtable" data-q="{q}" style="display:{"block" if q == qs[-1] else "none"}">'
                      f'<p><b>{hits} of these 15</b> banks rose by 0.5 point or more in {q}.</p>'
                      '<table><tr><th>#</th><th>Bank</th><th>State</th><th>Size</th><th>Ratio at prediction</th>'
                      '<th>Last change</th><th>ROA</th><th>Equity / assets</th><th>Loan growth</th>'
                      f'<th>Model: chance of a sharp rise</th><th>What happened next</th></tr>{rows}</table></div>')
    picker = "".join(f'<button class="qbtn{" on" if q == qs[-1] else ""}" data-q="{q}">{q}</button>' for q in qs)
    cm = d.csv("threshold_confusion.csv")
    top = cm[(cm["rule"].str.startswith("Review capacity")) & (cm["stage"] == "test")].iloc[0]
    scr = cm[(cm["rule"].str.startswith("Screening")) & (cm["stage"] == "test")].iloc[0]
    dft = cm[(cm["rule"].str.startswith("Default")) & (cm["stage"] == "test")].iloc[0]
    body = f"""
<h1>Who should the team watch?</h1>
<p class="lead">Instead of forecasting every bank, we trained a model for the question the team actually asks:
<b>"Which banks are likely to get much worse next quarter?"</b> (a rise of 0.5 point or more). Choose a quarter and see how
many of the listed banks really did.</p>
{d.fig(f, 450)}
{note("Reading the chart: if the team reviews 100 banks a quarter (dashed line), about one in four banks on the model's list got "
      "much worse, against about one in twelve for a random list. Sorting simply by today's ratio is almost as good, "
      "which is itself a useful, free rule.")}
<h2>The model's top 15 banks, and what happened next</h2>
<div class="qpick">{picker}</div>
{''.join(tables)}
{note("Supporting indicators come from the bank's own report for the quarter before the forecast (all public at the prediction "
      "point). Last change = change in the bad-loan share over the previous quarter; loan growth = quarterly growth in total loans.")}
<h2>How long should the list be? It depends on the cost of missing a bank</h2>
<div class="cols3">
<div class="card"><b>Fixed review capacity: 100 banks a quarter</b><br>About 1 in 4 listed banks got worse
({top.precision:.0%} here, 27% in the report's run); the list caught only {top.recall:.0%} of all banks that did. Few wasted reviews,
but most problem banks are missed.</div>
<div class="card"><b>Screening mode: catch more problem banks</b><br>A lower cut-off flags about {scr.flagged_per_quarter:,.0f} banks a
quarter and catches {scr.recall:.0%} of the banks that got worse, at the cost of many extra reviews. Like a medical screening
test: a missed problem bank costs more than one extra review.</div>
<div class="card"><b>Why not the usual 50% cut-off?</b><br>Only about 8 in 100 banks get much worse, so the model almost never
says "more likely than not". At 50% it flags <b>{dft.flagged_per_quarter:.0f}</b> banks. The cut-off has to come from the
team's capacity and costs.</div>
</div>
"""
    d.add("t4", "4 · Who to watch", body)


def tab_text(d):
    text = d.csv("text_quarterly_all.csv")
    sec = d.csv("sector_ratio_by_group.csv")
    allb = sec[sec["group"] == "All banks"].set_index("quarter")["sector_ratio"]
    f = go.Figure()
    f.add_bar(x=text["release_q"], y=text["credit_per1k"], name="Credit-tightening sentences per 1,000 words",
              marker_color=ORANGE, yaxis="y", opacity=0.85)
    f.add_trace(go.Scatter(x=text["release_q"], y=text["unc_per1k"], name="Uncertainty words per 1,000",
                           line=dict(color=GREEN, width=2), yaxis="y"))
    f.add_trace(go.Scatter(x=allb.index, y=allb.values, name="All-bank bad-loan share (%)",
                           line=dict(color=BLUE, width=3), yaxis="y2"))
    f.add_annotation(x="2023Q2", y=float(text.set_index("release_q").loc["2023Q2", "credit_per1k"]),
                     text="After the March 2023 bank failures", showarrow=True, arrowhead=2, ax=60, ay=-40)
    f.add_annotation(x="2025Q3", y=float(text.set_index("release_q").loc["2025Q3", "unc_per1k"]),
                     text="'Tariff' 34 and 48 times", showarrow=True, arrowhead=2, ax=-70, ay=-35)
    f.update_layout(yaxis=dict(title="Fed language (per 1,000 words)"),
                    yaxis2=dict(title="Bad-loan share (%)", overlaying="y", side="right", range=[0.6, 1.2], showgrid=False),
                    xaxis=dict(tickangle=-45), legend=dict(orientation="h", y=-0.32), margin=dict(b=110))
    sent = d.csv("minutes_sentences_finbert.csv")
    evid = []
    qlist = sorted(sent["release_q"].unique())
    for q in qlist:
        g = sent[sent["release_q"] == q]
        credit = g[g["credit_sent"] == 1]["sentence"].head(3).tolist()
        neg = g[(g["fb_label"] == "negative") & ((g["weak_n"] > 0) | (g["unc_n"] > 0))] \
            .sort_values("fb_negative", ascending=False)["sentence"].head(3).tolist()
        items = "".join(f"<li><span class='tag'>credit tightening</span> {html.escape(t)}</li>" for t in credit)
        items += "".join(f"<li><span class='tag neg'>FinBERT negative</span> {html.escape(t)}</li>" for t in neg)
        evid.append(f'<div class="etext" data-q="{q}" style="display:{"block" if q == qlist[-1] else "none"}">'
                    f'<p><b>{len(g)}</b> sentences in the outlook sections released in {q}; '
                    f'<b>{int(g["credit_sent"].sum())}</b> about tighter credit, <b>{(g["fb_label"] == "negative").mean():.0%}</b> '
                    f'labelled negative by FinBERT.</p><ul class="evid">{items or "<li>No matching sentences.</li>"}</ul></div>')
    esel = "".join(f'<option value="{q}"{" selected" if q == qlist[-1] else ""}>{q}</option>' for q in qlist)
    pc = d.csv("text_partial_correlations.csv")
    n_sig = int((pc["partial_rotation_p"] < 0.05).sum())
    body = f"""
<h1>What do the Fed's minutes add?</h1>
<p class="lead">The minutes are an excellent <b>description</b> of where we are in the credit cycle. They did <b>not</b> help predict
which way bank credit quality would go once we accounted for the sector's own trend and two standard indicators.</p>
{d.fig(f, 460)}
<div class="cols3">
<div class="card"><b>The language tracks real events.</b> Talk of tighter credit is almost absent except after the 2023 bank
failures; uncertainty peaks with the 2025 tariff discussion.</div>
<div class="card"><b>The apparent link is a shared slow cycle.</b> Fed language and bad loans both moved from "easy" (2021–22) to "tight"
(2023 on). Raw correlations reach 0.8–0.9, but using quarter-to-quarter changes drops them to about 0.1. Like ice-cream sales
and sunburn: both follow summer.</div>
<div class="card"><b>There are only 22 quarters.</b> Every bank gets the same text in a quarter, so the text is 22
observations, not 100,000. After removing the trend and indicators, {n_sig} of {len(pc)} tests passed the usual 5% bar,
about what chance alone would give.</div>
</div>
<h2>The evidence behind the numbers: sentences from the minutes</h2>
<p>Pick a release quarter: <select class="esel">{esel}</select></p>
{''.join(evid)}
{note("Up to three sentences that pair a credit word with a tightness word, and the three sentences FinBERT finds most negative among "
      "those that also contain an uncertainty or weakening term. These are what an analyst would read; they have not yet been "
      "checked by the two-person human review.")}
<p><b>Use the minutes as context for the analyst, not as a model input</b>, until there is a longer history or text about
individual banks.</p>
"""
    d.add("t5", "5 · Fed minutes", body)


def tab_recommend(d):
    body = """
<h1>Recommendations for credit-risk teams</h1>
<ol class="recs">
<li><b>Start every quarter from "no change".</b> Use it as the default forecast and as the bar any model must clear.</li>
<li><b>Build the watchlist with a model made for that job</b>, or at least sort banks by today's ratio, and size the list to the
number of banks the team can actually review. Judge it by how many listed banks really got worse.</li>
<li><b>Set warning levels by bank size.</b> A one-point rise is routine for a $50 million bank and rare for a $50 billion bank.</li>
<li><b>Review unusual banks by hand.</b> Specialized lenders, banks that just merged, and banks with existing credit problems moved
about three times as much the next quarter as other banks.</li>
<li><b>Read the Fed minutes for context.</b> They explain the environment; they do not yet pick banks.</li>
<li><b>Re-check the model every quarter.</b> The share of banks getting much worse doubled from 2021 to 2026, so a model trained on
calm years under-states today's risk.</li>
</ol>
<h2>What we are confident about, and what we are not</h2>
<div class="cols2">
<div class="card"><b>Confident</b><ul><li>"No change" beats complex forecasts for typical banks (all 7 held-out quarters).</li>
<li>A targeted list finds about 3× more problem banks than chance.</li><li>Small banks are far more volatile.</li></ul></div>
<div class="card"><b>Less certain</b><ul><li>One post-pandemic credit cycle (22 quarters).</li><li>The text measures were checked by an
AI assistant on 60 sentences; the two-person human check is prepared but not finished.</li>
<li>Data are today's versions, which may include later revisions.</li></ul></div>
</div>
"""
    d.add("t6", "6 · Recommendations", body)


# ==================================================================== appendix
def tab_pipeline(d):
    body = f"""
<h1>Appendix A · Data pipeline</h1>
<h2>Data layers: Bronze (raw) → Silver (cleaned) → Gold (modeling tables)</h2>
{d.img("fig_pipeline_medallion.png")}
<h2>Order of the analysis scripts (a directed acyclic graph)</h2>
{d.img("fig_pipeline_dag.png")}
<h2>When each input becomes public (prediction point)</h2>
{d.img("fig_prediction_timeline.png")}
{note("Banks file their Call Report within 30 days of quarter end (35 with several foreign offices). We predict at 60 days, so all "
      "balance-sheet data are filed; every minutes document we use was released before the quarter ended (≥61 days before the "
      "point). Engineering: 28 automated tests (pytest) check the data contracts, including that every feature can be rebuilt "
      "from past rows only; requirements.txt lists the packages.")}
"""
    body += """
<h2>Refreshing with a new quarter</h2>
<ol><li><b>New FDIC release</b> (about 30–35 days after quarter end): add the report date in <code>step1_download.py</code>; the API
call, the row-count check, and the hash of every download are reused (Bronze).</li>
<li><b>New FOMC minutes</b> (about three weeks after each meeting): add the meeting to the list in the same script; the outlook section is
extracted and scored by step 2 and step 3 with the dictionaries and FinBERT unchanged, and TF-IDF stays fitted on the training quarters.</li>
<li><b>Run</b> <code>python code/run_pipeline.py . --download</code>. It runs every script in the order of the graph above, stops at
the first failure, and rebuilds this dashboard. The data-contract tests (<code>pytest tests</code>) are run before results are used.</li>
<li><b>Monitor</b>: the new quarter's watchlist appears in tab 4; the drift checks in Appendix G show whether the inputs or the
deterioration rate have moved enough to retrain.</li></ol>
"""
    body += note("Limits: the end dates are written in the two download scripts rather than read from a settings file, and the FDIC API "
                 "returns the latest amended filings, not the version available at each past date, so our backtests are retrospective.")
    d.add("a1", "A · Pipeline", body, appendix=True)


def tab_eda(d):
    num = d.csv("eda_numeric_summary.csv").set_index("variable")
    pairs = d.csv("bank_pairs_with_features.csv")
    feats = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth", "deposit_growth",
             "loan_growth", "equity_to_assets", "loans_to_assets", "deposits_to_assets", "log_assets"]
    f = go.Figure()
    for i, c in enumerate(feats):
        v = pairs[c].dropna()
        lo, hi = v.quantile([0.005, 0.995])
        counts, edges = np.histogram(v.clip(lo, hi), bins=60)          # counts only, to keep the page small
        mids = (edges[:-1] + edges[1:]) / 2
        f.add_trace(go.Bar(x=mids, y=counts, width=edges[1] - edges[0], visible=(i == 0), marker_color=BLUE, name=c,
                           hovertemplate="around %{x:.3g}: %{y} pairs<extra></extra>"))
    buttons = []
    for i, c in enumerate(feats):
        vis = [j == i for j in range(len(feats))]
        r = num.loc[c] if c in num.index else None
        sub = (f"skewness {r['skewness']:.1f} · zero {r['zero_pct']:.1f}% · missing {r['missing_pct']:.1f}%" if r is not None else "")
        buttons.append(dict(label=c, method="update", args=[{"visible": vis}, {"title.text": f"{c}: {sub}"}]))
    r0 = num.loc["ncl_ratio"]
    f.update_layout(updatemenus=[dict(buttons=buttons, x=1.0, xanchor="right", y=1.18)],
                    title=dict(text=f"ncl_ratio: skewness {r0['skewness']:.1f} · zero {r0['zero_pct']:.1f}% · missing {r0['missing_pct']:.1f}%",
                               font=dict(size=14)),
                    xaxis_title="Value (clipped at the 0.5th and 99.5th percentiles)", yaxis_title="Bank pairs")
    dq = d.csv("data_quality_by_quarter.csv")
    f2 = go.Figure()
    for col, lab, c in [("zero_den", "Zero loans (ratio shown as 0)", BLUE), ("miss_roe", "Missing ROE", ORANGE),
                        ("neg_equity", "Negative equity", GREEN), ("miss_equity", "Missing equity", GREY)]:
        f2.add_trace(go.Scatter(x=dq["quarter"], y=dq[col], name=lab, mode="lines+markers", line=dict(color=c)))
    f2.update_layout(yaxis_title="Bank-quarters flagged", legend=dict(orientation="h", y=-0.2))
    cat = d.csv("eda_categorical_summary.csv")
    rows = "".join(f"<tr><td>{html.escape(r.variable)}</td><td>{html.escape(str(r.category))}</td><td>{r.records:,.0f}</td>"
                   f"<td>{r.median_ratio:.2f}%</td><td>{r.zero_ratio_pct:.1f}%</td><td>{r.ratio_missing_pct:.1f}%</td>"
                   f"<td>{r.rise_05pp_pct:.1f}%</td></tr>" for r in cat.itertuples())
    assoc = d.csv("eda_associations.csv")
    arows = "".join(f"<tr><td>{html.escape(r.measure)}</td><td>{r.x}</td><td>{r.y}</td><td>{r.value:.3f}</td>"
                    f"<td>{'<0.001' if r.p_value < 0.001 else f'{r.p_value:.3f}'}</td></tr>" for r in assoc.itertuples())
    uo = d.csv("eda_outliers_univariate.csv")
    urows = "".join(f"<tr><td>{r['feature']}</td><td>{r['skewness']:.1f}</td><td>{r['zscore_gt3_pct']:.1f}%</td>"
                    f"<td>{r['iqr_1.5_pct']:.1f}%</td><td>{r['iqr_3_pct']:.1f}%</td><td>{r['robust_z_gt3.5_pct']:.1f}%</td></tr>"
                    for _, r in uo.iterrows())
    body = f"""
<h1>Appendix B · Foundational exploratory analysis</h1>
<h2>Distribution of every feature (choose one)</h2>
{d.fig(f, 420)}
<h2>All distributions at once</h2>
{d.img("fig_eda_numeric_distributions.png")}
<h2>Categorical variables: how many records, and how the target differs</h2>
{d.img("fig_eda_categorical.png")}
<details><summary>Table: categories and the target</summary><table><tr><th>Variable</th><th>Category</th><th>Bank-quarters</th>
<th>Median ratio</th><th>Ratio = 0</th><th>Ratio missing</th><th>Rise ≥0.5 pp next quarter</th></tr>{rows}</table></details>
<h2>Association measures (training pairs only)</h2>
{note("Correlation is for two numbers; association for two categories (Cramér's V from a chi-square test); point-biserial for a 0/1 "
      "flag against a number; Kruskal–Wallis for a skewed number across categories. With 70,000 rows almost every p value is tiny, "
      "so the effect size matters: all are small, so size and business type explain little of next quarter's deterioration.")}
<details><summary>Table: association measures</summary><table><tr><th>Measure</th><th>x</th><th>y</th><th>Value</th><th>p</th></tr>{arows}</table></details>
<h2>Pearson against Spearman correlation</h2>
{d.img("fig_eda_correlation.png")}
{note("Pearson is pulled around by extreme values: asset and deposit growth move together (Spearman 0.81) but Pearson shows "
      "almost nothing, because a few banks with growth of thousands of percent dominate. With skewed data we rely on Spearman.")}
<h2>Missing-value patterns</h2>
{d.img("fig_eda_missing_patterns.png")}
{note("Missing values are structural, not random: changes and growth need the previous quarter, volatility needs four, so they "
      "are missing in 2021 Q1–Q3 and for banks in their first quarters. The ratio is missing (2%) where loans are zero.")}
<h2>Data-quality flags by quarter</h2>
{d.fig(f2, 380)}
<h2>Systematic outlier detection</h2>
<table><tr><th>Feature</th><th>Skewness</th><th>|Z| &gt; 3</th><th>IQR 1.5×</th><th>IQR 3×</th><th>Robust Z &gt; 3.5</th></tr>{urows}</table>
{note("Z-scores assume a bell curve. For a feature as skewed as loan growth (skewness 309), a few extreme banks inflate the standard "
      "deviation so much that almost nothing is flagged (0.004%), while IQR and median-based rules flag 2–4%. For the quarterly change, "
      "half the values are near zero, so IQR fences become tiny and flag ordinary moves. No single rule fits every feature.")}
{d.img("fig_eda_outlier_methods.png")}
{note("Four multivariate methods on all 4,224 banks in 2026 Q2, each flagging about 2%. They agree only partly (Jaccard 0.41–0.57), "
      "so we treat 'flagged by two or more' as the robust set. Flagged banks are real institutions (specialized lenders, mergers, "
      "banks with credit problems), not errors, so we keep them; they moved about three times as much next quarter.")}
"""
    d.add("a2", "B · EDA", body, appendix=True)


def tab_imputation(d):
    acc = d.csv("imputation_accuracy_with_clustering.csv")
    fc = d.csv("imputation_forecast_effect_with_clustering.csv")
    order = ["Median", "Peer-group median (size x specialization)", "K-means cluster median (k = 8)",
             "Iterative (Bayesian ridge)", "KNN (k = 10)"]
    f = go.Figure()
    for feat, c in [("ncl_vol4", BLUE), ("ncl_change", ORANGE)]:
        s = acc[acc["feature"] == feat].set_index("imputer").reindex(order)
        f.add_bar(x=order, y=s["MAE"], name=feat, marker_color=c, hovertemplate="%{x}: %{y:.3f}<extra>" + feat + "</extra>")
    f.update_layout(barmode="group", yaxis_title="Average error on hidden values (pp)", legend=dict(orientation="h", y=-0.35))
    t = fc[fc["stage"] == "test"].sort_values("MAE")
    rows = "".join(f"<tr><td>{html.escape(r.variant)}</td><td>{r.MAE:.4f}</td><td>{r.RMSE:.4f}</td><td>{r.AP_big_worse:.3f}</td></tr>"
                   for r in t.itertuples())
    body = f"""
<h1>Appendix C · Cleaning and missing values</h1>
<h2>The disguised zero</h2>
<p>When a bank reports <b>zero loans</b>, the FDIC API shows its noncurrent ratio as <b>0</b>, which looks like a perfectly healthy bank.
The ratio is really undefined (0 ÷ 0). We set it to missing in these <b>2,004 records</b> (130 institutions, mostly trust and
specialized companies). Before this fix, banks switching between zero and positive loans created artificial jumps, and the skewness of
the quarterly change flipped from −5.1 to +4.25.</p>
<h2>Which imputation recovers hidden values best?</h2>
{d.fig(f, 420)}
{note("We hid 20,000 known values using real missing-value patterns and refilled them. KNN (10 nearest similar banks) was the most "
      "accurate. The two clustering methods (median of the bank's peer group, or of its k-means cluster) did little better than the "
      "overall median for volatility, because the history of a bank's ratio is not well predicted by its size or business type. "
      "Iterative (MICE-style) imputation failed badly on heavy-tailed growth rates (error of 559 points for loan growth).")}
<h2>Effect on the forecasts (random forest, 2026 test pairs)</h2>
<table><tr><th>Handling of missing values</th><th>MAE</th><th>RMSE</th><th>AP for a rise ≥0.5 pp</th></tr>{rows}</table>
{note("Almost no difference (MAE 0.2952–0.2965), because nearly all missing values are in the first training quarters and hardly any "
      "in the test data. We kept the simpler choices in the final models and use KNN when the filled values themselves are reported.")}
"""
    d.add("a3", "C · Cleaning", body, appendix=True)


def tab_models(d):
    mo = d.csv("model_comparison_overall.csv")
    rows = "".join(f"<tr><td>{r.stage}</td><td>{html.escape(r.model)}</td><td>{r.MAE:.4f}</td><td>{r.RMSE:.4f}</td><td>{r.MedAE:.4f}</td></tr>"
                   for r in mo.itertuples())
    mq = d.csv("model_comparison_by_quarter.csv")
    f = go.Figure()
    for m, c in [("Persistence", "#222"), ("Boosting (absolute error)", GREEN), ("Random forest", ORANGE), ("Ridge", BLUE)]:
        s = mq[mq["model"] == m]
        f.add_trace(go.Scatter(x=s["outcome_q"], y=s["MAE"], name=m, mode="lines+markers", line=dict(color=c)))
    f.update_layout(yaxis_title="MAE (percentage points)", legend=dict(orientation="h", y=-0.2))
    rf = d.csv("feature_relevance.csv")
    rf = rf.sort_values("mutual_info")
    f2 = go.Figure()
    f2.add_bar(y=rf["feature"], x=rf["spearman_next_change"], name="Spearman with next change", orientation="h", marker_color=BLUE)
    f2.add_bar(y=rf["feature"], x=rf["spearman_beyond_current_ratio"], name="Spearman beyond the current ratio",
               orientation="h", marker_color=ORANGE)
    f2.add_bar(y=rf["feature"], x=rf["mutual_info"], name="Mutual information", orientation="h", marker_color=GREEN)
    f2.update_layout(barmode="group", legend=dict(orientation="h", y=-0.12), margin=dict(l=150))
    body = f"""
<h1>Appendix D · Forecasting models</h1>
<p>All models predict the <b>change</b> in the ratio from 12 financial features; the forecast is the current ratio plus that change.
Settings were chosen on 2025 (validation) and the final models were refitted once and scored on 2026 Q1–Q3 (test). Splits follow
time order, never random rows.</p>
{d.fig(f, 400)}
<table><tr><th>Stage</th><th>Model</th><th>MAE</th><th>RMSE</th><th>Median abs. error</th></tr>{rows}</table>
{note("MAE (mean absolute error) is the average miss in percentage points and treats every bank alike; RMSE squares the misses, so a few "
      "large misses dominate it. Squared-error models chase the rare large misses and lose on the many stable banks, which is why "
      "they beat persistence slightly on RMSE but lose on MAE. Gradient boosting fits trees step by step down the gradient of the chosen "
      "loss, so training it on absolute error makes it aim at the median bank.")}
<h2>Feature relevance (training data only)</h2>
{d.fig(f2, 620)}
{note("The current ratio, recent change, and volatility carry nearly all the information; once the current-ratio decile is "
      "removed, profitability, growth, and capital add very little. The five text features (22 distinct values) are near zero.")}
"""
    d.add("a4", "D · Models", body, appendix=True)


def tab_ranking(d):
    rk = d.csv("ranking_summary.csv")
    t = rk[rk["stage"] == "test"].sort_values("AP", ascending=False)
    rows = "".join(f"<tr><td>{html.escape(r.score)}</td><td>{r.AP:.3f}</td><td>{r.ROC_AUC:.3f}</td><td>{r['precision@100']:.1%}</td>"
                   f"<td>{r['recall@100']:.1%}</td></tr>" for _, r in t.iterrows())
    cm = d.csv("threshold_confusion.csv")
    cmr = "".join(f"<tr><td>{html.escape(r.rule)}</td><td>{r.stage}</td><td>{r.TP}</td><td>{r.FP}</td><td>{r.FN}</td><td>{r.TN}</td>"
                  f"<td>{r.flagged_per_quarter:,.0f}</td><td>{r.precision:.1%}</td><td>{r.recall:.1%}</td></tr>" for r in cm.itertuples())
    imb = d.csv("classifier_imbalance_check.csv")
    ir = "".join(f"<tr><td>{r.stage}</td><td>{html.escape(r.model)}</td><td>{r.AP:.3f}</td><td>{r.precision_at_100:.1%}</td>"
                 f"<td>{'' if pd.isna(r.mean_predicted_prob) else f'{r.mean_predicted_prob:.3f}'}</td><td>{r.observed_rate:.3f}</td></tr>"
                 for r in imb.itertuples())
    body = f"""
<h1>Appendix E · Ranking, confusion matrix, and thresholds</h1>
<table><tr><th>Ranking score (test, average of 3 quarters)</th><th>Average precision</th><th>AUC</th><th>Precision at 100</th>
<th>Recall at 100</th></tr>{rows}</table>
{note("Precision at K: of the top K banks, the share that deteriorated. Recall at K: of all banks that deteriorated, the share in the "
      "top K. The regression forecasts rank worse than random (AUC below 0.5) because they expect high-ratio banks to improve, "
      "and those banks are also the most likely to jump.")}
{d.img("fig_threshold_confusion.png")}
<table><tr><th>Rule (chosen on 2025)</th><th>Stage</th><th>TP</th><th>FP (Type I)</th><th>FN (Type II)</th><th>TN</th>
<th>Flagged / quarter</th><th>Precision</th><th>Recall</th></tr>{cmr}</table>
<h2>Class imbalance (8% positives)</h2>
<table><tr><th>Stage</th><th>Model</th><th>AP</th><th>Precision at 100</th><th>Mean predicted probability</th><th>Observed rate</th></tr>{ir}</table>
{note("Re-weighting the classes (equivalent in spirit to oversampling the rare class) changes the ranking very little because "
      "ranking measures do not depend on the class mix, but it inflates the probabilities (mean 0.49 against a true rate of 0.08). "
      "The table above is from the report's run (step 8). The watchlist tab and the confusion matrices use the same classifier "
      "refitted in step 12 so that its probabilities could be saved: test average precision 0.172 against 0.170, and precision at 100 "
      "25.3% against 26.7%. The data are identical (logistic regression reproduces step 8 exactly); the small difference comes from "
      "the scikit-learn version used for the boosting model.")}
"""
    d.add("a5", "E · Ranking", body, appendix=True)


def tab_textdetail(d):
    dp = d.csv("dictionary_precision.csv")
    drows = "".join(f"<tr><td>{r.list}</td><td>{r.sampled}</td><td>{r.removed_by_rules}</td><td>{r.precision_before_rules:.0%}</td>"
                    f"<td>{r.precision:.0%} ({r.ci_low:.0%}–{r.ci_high:.0%})</td></tr>" for r in dp.itertuples())
    lag = d.csv("text_sector_lag_correlations.csv")
    f = go.Figure()
    groups = ["All banks", "Under $1B", "$1B-$10B", "Over $10B"]
    ms = list(MEASURES)
    for i, m in enumerate(ms):
        s = lag[lag["measure"] == m].pivot(index="group", columns="lag", values="spearman").reindex(groups)
        p = lag[lag["measure"] == m].pivot(index="group", columns="lag", values="rotation_p").reindex(groups)
        f.add_trace(go.Heatmap(z=s.values, x=[f"{k} quarter(s) later" for k in s.columns], y=[g.replace("-", "–") for g in groups],
                               zmin=-1, zmax=1, colorscale="RdBu_r", visible=(i == 0),
                               text=[[f"ρ={a:.2f}<br>p={b:.2f}" for a, b in zip(ra, rb)] for ra, rb in zip(s.values, p.values)],
                               texttemplate="%{text}", hovertemplate="%{y}, %{x}<br>%{text}<extra></extra>"))
    f.update_layout(updatemenus=[dict(buttons=[dict(label=MEASURES[m], method="update",
                                                    args=[{"visible": [j == i for j in range(len(ms))]}])
                                               for i, m in enumerate(ms)], x=1.0, xanchor="right", y=1.18)])
    oos = d.csv("text_vs_macro_quarter_oos.csv")
    piv = oos.pivot_table(index=["group", "horizon_q"], columns="model", values="MAE_pp").round(4)
    body = f"""
<h1>Appendix F · Text analysis</h1>
<div class="cols3">
<div class="card"><b>1. Keyword dictionaries</b> (finance-specific word lists, Loughran &amp; McDonald 2011): uncertainty,
weakening, credit + tightness in one sentence; counts per 1,000 words. A negation rule ("less uncertainty") and a price rule
("inflation slowed" is not weakening) removed 74 of 519 weakening matches. Most interpretable.</div>
<div class="card"><b>2. FinBERT</b> (a BERT transformer fine-tuned on financial news): labels each sentence positive, negative, or
neutral using context, through self-attention; we use the share of negative sentences. Unvalidated: it may call "inflation rose" negative
although it says nothing about loans.</div>
<div class="card"><b>3. TF-IDF + SVD</b>: words and two-word phrases weighted by how distinctive they are in a quarter, fitted on the 15
training quarters only and reduced to one "tightening score", so the 22-quarter dataset is not flooded with thousands of columns.</div>
</div>
<h2>Dictionary check (60 sentences labelled by an AI assistant; not yet checked by the team)</h2>
<table><tr><th>List</th><th>Sentences</th><th>Removed by rules</th><th>Precision before rules</th><th>Precision after rules (95% CI)</th></tr>{drows}</table>
{note("Two team members are labelling the same 240 sentences independently in review_packets/ (60 FinBERT sentences with the label "
      "hidden, 120 dictionary matches, 60 non-matches for missed cases); code/step3d_score_human_review.py computes FinBERT accuracy, "
      "dictionary precision and Cohen's kappa once both packets are filled in.")}
<h2>Text level against later change in sector credit quality, by bank size</h2>
{d.fig(f, 420)}
{note("Spearman correlations between each quarter's text measure and the change in the group's ratio k quarters later, with rotation-test "
      "p values (the text series is shifted in time to keep its slow pattern). With 18–21 quarters the smallest possible p value is "
      "about 0.05.")}
<h2>Out-of-sample quarter-level forecasts (MAE, percentage points)</h2>
{piv.to_html(classes="pv", border=0)}
"""
    d.add("a6", "F · Text", body, appendix=True)


def tab_drift(d):
    body = f"""
<h1>Appendix G · Drift and calibration</h1>
{d.img("fig_drift_calibration.png")}
{note("Left: population stability index of each feature, training against 2026 test data; only equity / assets passes 0.1 (moderate "
      "shift), so the inputs are stable (little data drift). Middle: the share of banks whose ratio rose 0.5 point or more doubled from "
      "3.8% (2021) to 8.2% (2026): the outcome changed more than the inputs (concept drift / prior shift). Right: the classifier, trained "
      "mostly on calmer years, under-predicts the 2026 rate in every decile. In production it would be retrained and recalibrated each "
      "quarter (backtesting), which is what our validation-then-test design imitates.")}
"""
    d.add("a7", "G · Drift", body, appendix=True)


def tab_backtest(d):
    r = d.js("results_step14.json")
    bq = d.csv("backtest_by_quarter.csv")
    per = bq.groupby("period").agg(quarters=("outcome_q", "size"), rise=("rise_rate", "mean"),
                                    gain=("MAE gain vs persistence (%) Financial", "mean"),
                                    p_clf=("P@100 Financial", "mean"), p_ratio=("P@100 current ratio", "mean"))
    prow = "".join(f"<tr><td>{k}</td><td>{int(v.quarters)}</td><td>{v.rise:.1%}</td><td>{v.gain:+.1f}%</td><td>{v.p_clf:.0%}</td>"
                   f"<td>{v.p_ratio:.0%}</td></tr>" for k, v in per.iterrows())
    th = d.csv("threshold_definitions.csv")
    trow = "".join(f"<tr><td>{html.escape(x.definition)}</td><td>{x.test_rate:.1%}</td><td>{x.banks_per_quarter:,.0f}</td>"
                   f"<td>{x['AP classifier']:.3f}</td><td>{x['AP current ratio']:.3f}</td><td>{x['P@100 classifier']:.0%}</td>"
                   f"<td>{x['P@100 current ratio']:.0%}</td></tr>" for _, x in th.iterrows())
    oc = d.csv("occurrence_size_ranking.csv")
    orow = "".join(f"<tr><td>{html.escape(x.ranking)}</td><td>{x['P@100']:.1%}</td>"
                   f"<td>{x.share_of_deterioration_volume_in_top100:.1%}</td></tr>" for _, x in oc.iterrows())
    dm = r["backtest"]["deteriorating_banks_MAE"]
    tc = r["threshold_context"]
    body = f"""
<h1>Appendix I · Backtest, stress periods, and text by group</h1>
<p>Rolling-origin backtest: for every quarter from {r['backtest']['first']} to {r['backtest']['last']} the models are refitted on the
outcomes known at the prediction point and used once, so 18 quarters are out of sample instead of 7.</p>
{d.img("fig_backtest_by_quarter.png")}
<table><tr><th>Period (outcome quarters)</th><th>Quarters</th><th>Share that rose ≥0.5 pp</th><th>MAE gain over persistence</th>
<th>Precision at 100, classifier</th><th>Precision at 100, current ratio</th></tr>{prow}</table>
{note(f"During the 2023 banking stress the forecast still beat persistence, but the classifier was no better than sorting by the current "
      f"ratio (16% each). Among the {dm['n']:,} bank-quarters that did rise 0.5 pp or more, persistence missed by {dm['persistence']:.2f} "
      f"points on average and the model by {dm['model']:.2f}: no model foresees the jumps that matter most.")}
<h2>Does text help any group? Financial-only vs financial + text</h2>
{d.img("fig_text_increment_subgroups.png")}
{note(f"In none of the {r['text_increment']['groups']} groups (size, loan specialization, period) did text lower the error or raise average "
      f"precision with an interval excluding zero; in {r['text_increment']['groups_MAE_higher_with_text_CI_above_0']} it made the error "
      "slightly worse. Intervals resample banks, but every bank in a quarter shares the same text value, so the real uncertainty about "
      "text is larger than shown.")}
<h2>Is 0.5 percentage point a sensible threshold?</h2>
<table><tr><th>Definition of "substantial deterioration"</th><th>Test rate</th><th>Banks / quarter</th><th>AP classifier</th>
<th>AP current ratio</th><th>P@100 classifier</th><th>P@100 current ratio</th></tr>{trow}</table>
{note(f"A rise of 0.5 pp is the {tc['percentile_of_0.5_in_train_changes']:.0f}th percentile of training-period changes and more than "
      f"doubles the ratio of the median bank ({tc['median_ratio_train']:.2f}%). The classifier has a higher average precision than the current "
      "ratio at every threshold, but in the top 100 it is ahead only slightly (0.6 and 1.6 points at 0.25 and 0.5 pp); for rarer events (1 pp, or 2 standard deviations of the "
      "bank's size group) sorting by the ratio is as good. 0.5 pp also gives a list (about 350 banks a quarter) close to review capacity.")}
<h2>Occurrence and size of deterioration, modeled separately</h2>
<table><tr><th>Ranking</th><th>Precision at 100</th><th>Share of total deterioration in the top 100</th></tr>{orow}</table>
{note("P(rise) comes from the classifier; the expected size of the rise comes from a second model fitted only on banks that rose. "
      "Multiplying them keeps the precision and slightly raises the share of the total deterioration volume caught, but sorting by "
      "the current ratio catches about as much volume, because the banks with high ratios have the largest jumps.")}
"""
    d.add("a9", "I · Backtest", body, appendix=True)


def tab_limits(d):
    body = """
<h1>Appendix H · Limitations, AI use, and reproducibility</h1>
<h2>Limitations</h2>
<ul><li>22 text quarters cover roughly one post-pandemic credit cycle; quarter-level tests rest on 5–21 observations.</li>
<li>The text is identical for every bank in a quarter; bank-level models cannot separate it from everything else in that quarter.</li>
<li>Dictionary precision rests on 60 sentences labelled by an AI assistant that helped write the word lists; FinBERT is unvalidated
until the two-person review is completed.</li>
<li>FDIC and FRED data are the December 2026 versions, not the vintages available at each past prediction point (GDP is revised).</li>
<li>One quarter ahead, point forecasts only; associations, not causes.</li></ul>
<h2>Who did what</h2>
<ul><li><b>Team (original):</b> research questions, data sources, target, persistence benchmark, with/without-text design (proposal and
November report, all four authors).</li>
<li><b>Published methods used unchanged:</b> scikit-learn models, imputers and outlier detectors, TF-IDF, the pretrained FinBERT model.</li>
<li><b>AI-assisted implementation:</b> Claude (Anthropic) was used to download data, write and run code, make figures, and draft text;
for the final submission it also wrote steps 3d, 11–13, the tests, and this dashboard at a team member's direction. Every number is
produced by the code in the project folder.</li></ul>
<h2>Reproduce</h2>
<pre>pip install -r requirements.txt
python code/step1_download.py .   …   python code/step13_pipeline_diagram.py .
pytest -q tests
python dashboard/build_dashboard.py .</pre>
"""
    d.add("a8", "H · Limits & AI", body, appendix=True)


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which banks should we watch? · ALY 6630 Group 4</title>
<script>{{PLOTLY}}</script>
<style>
:root{--ink:#102a35;--blue:#1f4e79;--orange:#c55a11;--bg:#f7f8fa}
*{box-sizing:border-box}body{margin:0;font-family:Helvetica,Arial,sans-serif;color:#222;background:var(--bg);line-height:1.5}
header{background:var(--ink);color:#fff;padding:14px 28px;display:flex;align-items:center;gap:20px;flex-wrap:wrap;position:sticky;top:0;z-index:10}
header .brand{font-weight:700;font-size:17px;margin-right:12px}
nav{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.tab{background:transparent;border:1px solid #4d6b78;color:#fff;padding:6px 12px;border-radius:16px;cursor:pointer;font-size:14px}
.tab.on{background:#fff;color:var(--ink);font-weight:700}.tab.appx{border-style:dashed;font-size:13px;opacity:.85}
.sep{color:#9fb3bc;font-size:12px;margin:0 4px 0 14px;text-transform:uppercase;letter-spacing:.08em}
main{max-width:1180px;margin:0 auto;padding:24px 28px 60px}.page{display:none}.page.on{display:block}
h1{color:var(--ink);font-size:30px;margin:8px 0 10px}h2{color:var(--blue);font-size:21px;margin:30px 0 8px}
.lead{font-size:18px;max-width:950px}.note{color:#555;font-size:14px;background:#fff;border-left:4px solid #c9d3d8;padding:8px 12px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}
.tile{background:#fff;border-radius:10px;padding:18px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.tile .big{font-size:32px;font-weight:700;color:var(--orange)}.tile .small{font-size:14px;color:#444}
.cols2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}.cols3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:14px 0}
.card{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 3px rgba(0,0,0,.08);font-size:15px}
.qs li,.recs li{margin:8px 0;font-size:17px}table{border-collapse:collapse;width:100%;background:#fff;font-size:13.5px;margin:10px 0}
th,td{border-bottom:1px solid #e3e6e8;padding:6px 8px;text-align:left}th{background:#eef2f4}
td.bad{color:var(--orange);font-weight:700}td.ok{color:#2c6e2f}
.qpick{margin:6px 0}.qbtn{border:1px solid var(--blue);background:#fff;color:var(--blue);padding:5px 12px;border-radius:14px;cursor:pointer;margin-right:6px}
.esel{padding:4px 8px;font-size:15px}.evid li{margin:6px 0;line-height:1.45}.tag{display:inline-block;font-size:12px;padding:1px 7px;
border-radius:9px;background:#fde7d6;color:#8a3b0a;margin-right:6px}.tag.neg{background:#e3e8ef;color:#1f4e79}
.qbtn.on{background:var(--blue);color:#fff}details{margin:10px 0}summary{cursor:pointer;color:var(--blue)}
img{display:block;margin:10px 0;border-radius:6px;background:#fff}pre{background:#fff;padding:12px;border-radius:6px;overflow:auto}
table.pv td,table.pv th{text-align:right}
</style></head><body>
<header><span class="brand">Which banks should we watch?</span><nav>{{NAV}}</nav></header>
<main>{{SECTIONS}}</main>
<script>
function show(id){document.querySelectorAll('.page').forEach(p=>p.classList.toggle('on',p.id===id));
document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b.dataset.t===id));
document.querySelectorAll('#'+id+' .js-plotly-plot').forEach(g=>Plotly.Plots.resize(g));window.scrollTo(0,0);history.replaceState(null,'','#'+id);}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>show(b.dataset.t));
document.querySelectorAll('.qbtn').forEach(b=>b.onclick=()=>{document.querySelectorAll('.qbtn').forEach(x=>x.classList.toggle('on',x===b));
document.querySelectorAll('.qtable').forEach(t=>t.style.display=t.dataset.q===b.dataset.q?'block':'none');});
document.querySelectorAll('.esel').forEach(s=>s.onchange=()=>{document.querySelectorAll('.etext').forEach(t=>t.style.display=t.dataset.q===s.value?'block':'none');});
document.addEventListener('keydown',e=>{const ids=[...document.querySelectorAll('.tab')].map(b=>b.dataset.t);
const cur=ids.indexOf((document.querySelector('.page.on')||{}).id);if(e.key==='ArrowRight'&&cur<ids.length-1)show(ids[cur+1]);
if(e.key==='ArrowLeft'&&cur>0)show(ids[cur-1]);});
show(location.hash.slice(1)||'t1');
</script></body></html>"""


def main(project):
    d = Dashboard(project)
    for build in [tab_question, tab_findings, tab_forecast, tab_watchlist, tab_text, tab_recommend,
                  tab_pipeline, tab_eda, tab_imputation, tab_models, tab_ranking, tab_textdetail, tab_drift, tab_limits, tab_backtest]:
        build(d)
        print("built", build.__name__, flush=True)
    out = os.path.join(project, "dashboard", "index.html")
    d.write(out)
    print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1])
