"""Step 11: foundational exploratory analysis asked for in the instructor's feedback
("extensive foundational EDA, including numerical and categorical distribution plots,
missing-value patterns and systematic outlier detection") and the course methods that
earlier steps did not cover.
  (a) numerical distributions of the target and every feature (one histogram each, with
      skewness, share of zeros, and share missing);
  (b) categorical distributions (size group, FDIC specialization, charter class,
      community-bank flag) and the target in each category, plus association measures:
      Cramer's V and chi-square for category pairs, Kruskal-Wallis for a number across
      categories, point-biserial correlation for the 0/1 deterioration flag;
  (c) Pearson against Spearman correlation of the features (training pairs only);
  (d) missing-value patterns by feature and quarter, and the most common combinations;
  (e) systematic outlier detection: Z-score, IQR (1.5x and 3x), and robust (median/MAD)
      Z-score for each feature; Isolation Forest, LOF, DBSCAN, and k-nearest-neighbour
      distance for whole banks in 2026 Q2, with the overlap between methods;
  (f) clustering-based imputation (peer-group median and k-means cluster median), tested
      with the same hidden-value protocol and the same forecast check as step 7 / step 8;
  (g) prediction-point timeline: when each input becomes public.
Every fitted step (scaler, imputer, cluster centres) uses training rows only.
Run:  python step11_foundational_eda.py <project folder>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from bank_text_tools import size_group, quarter_number, add_bank_features

SEED = 6630
FIN = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "asset_growth",
       "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
       "deposits_to_assets", "log_assets"]
OUT = ["ncl_ratio", "ncl_change", "ncl_vol4", "ROA", "asset_growth", "deposit_growth", "loan_growth",
       "equity_to_assets", "loans_to_assets", "deposits_to_assets", "log_assets"]
LABELS = {"ncl_ratio": "Noncurrent loan ratio (%)", "ncl_change": "Quarterly change (pp)",
          "ncl_vol4": "Volatility, 4 quarters (pp)", "worse_streak": "Consecutive increases",
          "ROA": "ROA (%)", "ROE": "ROE (%)", "asset_growth": "Asset growth (%)",
          "deposit_growth": "Deposit growth (%)", "loan_growth": "Loan growth (%)",
          "equity_to_assets": "Equity / assets (%)", "loans_to_assets": "Loans / assets (%)",
          "deposits_to_assets": "Deposits / assets (%)", "log_assets": "Log assets",
          "assets_musd": "Total assets ($M, log scale)", "NTLNLSR": "Net charge-off rate (%)",
          "next_change": "Next-quarter change (pp)"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
esc = lambda t: t.replace("$", r"\$")


def save(fig, fdir, name):
    """Save one figure as SVG, PDF and PNG (same convention as step 6)."""
    fig.tight_layout()
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(fdir, f"{name}.{ext}"))
    fig.savefig(os.path.join(fdir, f"{name}.png"), dpi=200)
    plt.close(fig)


def summarize(s):
    """Descriptive statistics of one numeric series, including the shape of its distribution."""
    v = s.dropna()
    return {"n": int(v.size), "missing_pct": float(s.isna().mean() * 100), "mean": v.mean(), "sd": v.std(),
            "min": v.min(), "p1": v.quantile(0.01), "p25": v.quantile(0.25), "median": v.median(),
            "p75": v.quantile(0.75), "p99": v.quantile(0.99), "max": v.max(), "skewness": v.skew(),
            "excess_kurtosis": v.kurt(), "zero_pct": float((v == 0).mean() * 100)}


def cramers_v(a, b):
    """Cramer's V (bias-corrected, Bergsma 2013) and the chi-square p value for two categorical series."""
    table = pd.crosstab(a, b)
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    r, k = table.shape
    phi2 = chi2 / n
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2c / max(min(kc - 1, rc - 1), 1e-12))), float(p)


class PeerGroupImputer:
    """Fill a missing value with the training median of the bank's peer group
    (asset-size group x FDIC specialization group); fall back to the size-group median,
    then to the overall median, when a group has fewer than `min_rows` training rows.
    This is the 'clustering' idea from class with groups that the FDIC already defines."""

    def __init__(self, min_rows=30):
        self.min_rows = min_rows

    def fit(self, X, groups):
        df = pd.DataFrame(X).assign(size=groups[:, 0], spec=groups[:, 1])
        cols = list(range(X.shape[1]))
        self.overall_ = np.nanmedian(X, axis=0)
        self.by_size_ = df.groupby("size")[cols].median()
        g = df.groupby(["size", "spec"])
        self.by_peer_ = g[cols].median()[g.size() >= self.min_rows]
        return self

    def transform(self, X, groups):
        out = X.copy()
        for i in np.where(np.isnan(X).any(axis=1))[0]:
            key = (groups[i, 0], groups[i, 1])
            if key in self.by_peer_.index:
                fill = self.by_peer_.loc[key].to_numpy(dtype=float)
            elif groups[i, 0] in self.by_size_.index:
                fill = self.by_size_.loc[groups[i, 0]].to_numpy(dtype=float)
            else:
                fill = self.overall_
            fill = np.where(np.isnan(fill), self.overall_, fill)
            miss = np.isnan(out[i])
            out[i, miss] = fill[miss]
        return out


class ClusterImputer:
    """K-means imputation: cluster complete training rows (standardized), assign every
    incomplete row to the nearest centre using only the features it reports, and fill the
    gaps with that cluster's median."""

    def __init__(self, k=8, seed=SEED):
        self.k, self.seed = k, seed

    def fit(self, X):
        self.scaler_ = StandardScaler().fit(X)                         # NaN-aware
        complete = X[~np.isnan(X).any(axis=1)]
        Z = self.scaler_.transform(complete)
        self.km_ = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(Z)
        self.medians_ = np.vstack([np.median(complete[self.km_.labels_ == c], axis=0) for c in range(self.k)])
        return self

    def assign(self, X):
        Z = self.scaler_.transform(X)
        seen = ~np.isnan(Z)
        Zf = np.where(seen, Z, 0.0)
        d = (((Zf[:, None, :] - self.km_.cluster_centers_[None, :, :]) ** 2) * seen[:, None, :]).sum(axis=2)
        return d.argmin(axis=1)

    def transform(self, X):
        out = X.copy()
        rows = np.where(np.isnan(X).any(axis=1))[0]
        if len(rows):
            lab = self.assign(X[rows])
            fill = self.medians_[lab]
            sub = out[rows]
            sub[np.isnan(sub)] = fill[np.isnan(sub)]
            out[rows] = sub
        return out


def load_panel(project):
    """Raw FDIC panel with the same cleaning as step 4 (ratio missing when loans are zero)."""
    raw = pd.read_csv(os.path.join(project, "data", "fdic_raw", "fdic_panel_2021Q1_2026Q3.csv"))
    panel = raw.rename(columns={"NCLNLSR": "ncl_ratio"})
    panel["REPDTE"] = pd.to_datetime(panel["REPDTE"].astype(str), format="%Y%m%d")
    panel["qnum"] = quarter_number(panel["REPDTE"])
    panel["quarter"] = panel["REPDTE"].dt.to_period("Q").astype(str)
    panel["size_group"] = size_group(panel["ASSET"])
    panel["CB"] = pd.to_numeric(panel["CB"], errors="coerce")
    panel.loc[~(panel["LNLSGRJ"] > 0), "ncl_ratio"] = np.nan
    feat = add_bank_features(panel)
    feat["assets_musd"] = feat["ASSET"] / 1000
    return feat[feat["REPDTE"] <= "2026-06-30"].copy()


# ------------------------------------------------------------------ (a) numerical distributions
def numeric_distributions(feat, fdir, pdir):
    cols = ["ncl_ratio", "ncl_change", "ncl_vol4", "worse_streak", "ROA", "ROE", "NTLNLSR",
            "asset_growth", "deposit_growth", "loan_growth", "equity_to_assets", "loans_to_assets",
            "deposits_to_assets", "assets_musd", "log_assets"]
    table = pd.DataFrame({c: summarize(feat[c]) for c in cols}).T
    table.index.name = "variable"
    table.to_csv(os.path.join(pdir, "eda_numeric_summary.csv"))
    fig, axes = plt.subplots(4, 4, figsize=(13, 11))
    for ax, c in zip(axes.flat, cols):
        v = feat[c].dropna()
        if c == "assets_musd":
            ax.hist(np.log10(v[v > 0]), bins=50, color="#1f4e79")
            ax.set_xticks([1, 2, 3, 4, 5, 6])
            ax.set_xticklabels(["10", "100", "1K", "10K", "100K", "1M"])
        elif c == "worse_streak":
            counts = v.clip(upper=6).value_counts().sort_index()
            ax.bar(counts.index, counts.values, color="#1f4e79")
            ax.set_xticks(range(7))
            ax.set_xticklabels(["0", "1", "2", "3", "4", "5", "6+"])
        else:
            lo, hi = v.quantile([0.005, 0.995])
            ax.hist(v.clip(lo, hi), bins=50, color="#1f4e79")
        ax.set_title(esc(LABELS[c]), fontsize=10.5)
        r = table.loc[c]
        left = r["skewness"] < 0                                         # left-skewed: put the box on the left
        ax.text(0.02 if left else 0.98, 0.95, f"skew {r['skewness']:.1f}\nzero {r['zero_pct']:.1f}%\nmissing {r['missing_pct']:.1f}%",
                transform=ax.transAxes, ha="left" if left else "right", va="top", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
        ax.tick_params(labelsize=8.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}K" if x >= 1000 else f"{x:.0f}"))
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.0, 0.5, "Bank-quarters, 2021 Q1–2026 Q2.\nValues outside the 0.5th–99.5th\n"
                       "percentiles are shown at those\npercentiles; statistics use all\nvalues.", fontsize=9.5)
    save(fig, fdir, "fig_eda_numeric_distributions")
    return table


# ------------------------------------------------------------------ (b) categorical distributions and associations
def categorical_distributions(feat, pairs, fdir, pdir):
    feat = feat.copy()
    feat["community_bank"] = feat["CB"].map({1.0: "Community bank", 0.0: "Not community bank"}).fillna("Not reported")
    pairs = pairs.copy()
    pairs["community_bank"] = pairs["CB"].map({1.0: "Community bank", 0.0: "Not community bank"}).fillna("Not reported")
    pairs["big_worse"] = (pairs["next_change"] >= 0.5).astype(int)
    spec_short = {"COMMERCIAL LENDING SPECIALIZATION": "Commercial lending", "AGRICULTURAL SPECIALIZATION": "Agricultural",
                  "ALL OTHER UNDER 1 BILLION": "All other < $1B", "MORTGAGE LENDING SPECIALIZATION": "Mortgage lending",
                  "OTHER SPECIALIZED UNDER 1 BILLION": "Other specialized < $1B", "ALL OTHER OVER 1 BILLION": "All other > $1B",
                  "CONSUMER LENDING SPECIALIZATION": "Consumer lending", "CREDIT-CARD SPECIALIZATION": "Credit card",
                  "INTERNATIONAL SPECIALIZATION": "International"}
    class_short = {"NM": "NM: state, non-member", "SM": "SM: state, Fed member", "N": "N: national bank",
                   "SI": "SI: state savings bank", "SB": "SB: federal savings bank", "SL": "SL: state S&L",
                   "OI": "OI: U.S. branch of foreign bank", "NC": "NC: noninsured trust / other"}
    for d in (feat, pairs):
        d["specialization"] = d["SPECGRPDESC"].map(spec_short).fillna("Not reported")
        d["charter_class"] = d["BKCLASS"].map(class_short).fillna(d["BKCLASS"])
        d["size"] = d["size_group"].astype(str)
    cats = [("size", "Asset-size group"), ("specialization", "FDIC specialization group"),
            ("charter_class", "Charter class"), ("community_bank", "Community-bank flag")]
    rows = []
    for col, title in cats:
        rec = feat.groupby(col, observed=True).agg(records=("CERT", "size"), banks=("CERT", "nunique"),
                                                   median_ratio=("ncl_ratio", "median"),
                                                   zero_ratio_pct=("ncl_ratio", lambda s: (s == 0).mean() * 100),
                                                   ratio_missing_pct=("ncl_ratio", lambda s: s.isna().mean() * 100))
        rise = pairs.groupby(col, observed=True)["big_worse"].agg(["mean", "size"])
        rec["rise_05pp_pct"] = rise["mean"] * 100
        rec["pairs"] = rise["size"]
        rec["records_pct"] = rec["records"] / rec["records"].sum() * 100
        for cat, r in rec.iterrows():
            rows.append({"variable": title, "category": cat, **r.to_dict()})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(pdir, "eda_categorical_summary.csv"), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    for ax, (col, title) in zip(axes.flat, cats):
        t = table[table["variable"] == title].sort_values("records")
        y = np.arange(len(t))
        ax.barh(y, t["records"], color="#1f4e79")
        ax.set_yticks(y)
        ax.set_yticklabels([esc(c) for c in t["category"]], fontsize=9)
        ax.set_xlabel("Bank-quarters")
        ax.set_title(esc(title), fontsize=11, loc="left")
        xmax = t["records"].max()
        ax.set_xlim(0, xmax * 2.25)
        for yi, (_, r) in zip(y, t.iterrows()):
            ax.text(r["records"] + xmax * 0.02, yi,
                    f"median {r['median_ratio']:.2f}% | zero {r['zero_ratio_pct']:.0f}% | rise≥0.5pp {r['rise_05pp_pct']:.1f}%",
                    va="center", fontsize=8)
    save(fig, fdir, "fig_eda_categorical")

    # association measures (teacher: correlation for numbers, association for categories,
    # point-biserial for a binary against a number); training pairs only
    train = pairs[pairs["split"] == "train"]
    assoc = []
    names = ["size", "specialization", "charter_class", "community_bank", "big_worse"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v, p = cramers_v(train[a], train[b])
            assoc.append({"measure": "Cramer's V (chi-square)", "x": a, "y": b, "value": v, "p_value": p, "n": len(train)})
    for a in names[:4]:
        groups = [g["ncl_ratio"].dropna().to_numpy() for _, g in train.groupby(a, observed=True) if g["ncl_ratio"].notna().sum() > 5]
        h, p = stats.kruskal(*groups)
        n = sum(len(g) for g in groups)
        eps2 = (h - len(groups) + 1) / (n - len(groups))               # epsilon-squared effect size
        assoc.append({"measure": "Kruskal-Wallis epsilon-squared", "x": a, "y": "ncl_ratio", "value": eps2, "p_value": p, "n": n})
    for f in FIN:
        ok = train[f].notna()
        r, p = stats.pointbiserialr(train.loc[ok, "big_worse"], train.loc[ok, f])
        assoc.append({"measure": "Point-biserial r", "x": "big_worse", "y": f, "value": r, "p_value": p, "n": int(ok.sum())})
    assoc = pd.DataFrame(assoc)
    assoc.to_csv(os.path.join(pdir, "eda_associations.csv"), index=False)
    return table, assoc


# ------------------------------------------------------------------ (c) Pearson vs Spearman
def correlation_maps(pairs, fdir, pdir):
    train = pairs[pairs["split"] == "train"]
    cols = FIN + ["next_change"]
    pear = train[cols].corr(method="pearson")
    spear = train[cols].corr(method="spearman")
    cov = train[cols].cov()
    pear.to_csv(os.path.join(pdir, "eda_corr_pearson_train.csv"))
    spear.to_csv(os.path.join(pdir, "eda_corr_spearman_train.csv"))
    cov.to_csv(os.path.join(pdir, "eda_covariance_train.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    short = [LABELS[c].split(" (")[0] for c in cols]
    for ax, m, name in [(axes[0], pear, "Pearson (linear, sensitive to extremes)"),
                        (axes[1], spear, "Spearman (rank, robust to skew)")]:
        im = ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(short, rotation=60, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(cols)))
        ax.set_yticklabels(short if ax is axes[0] else [], fontsize=8.5)
        ax.set_title(name, fontsize=11)
        for i in range(len(cols)):
            for j in range(len(cols)):
                val = m.iloc[i, j]
                if abs(val) >= 0.2 and i != j:
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if abs(val) > 0.6 else "black")
    fig.colorbar(im, ax=axes, shrink=0.7, label="Correlation")
    fig.savefig(os.path.join(fdir, "fig_eda_correlation.svg"), bbox_inches="tight")
    fig.savefig(os.path.join(fdir, "fig_eda_correlation.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fdir, "fig_eda_correlation.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    diff = (spear - pear).where(~np.eye(len(cols), dtype=bool))
    big = diff.stack().abs().sort_values(ascending=False)
    return {"largest_spearman_minus_pearson": {f"{a} | {b}": round(float(diff.loc[a, b]), 3)
                                               for a, b in big.index[:10:2]},
            "spearman_next_change": spear["next_change"].drop("next_change").round(3).to_dict(),
            "pearson_next_change": pear["next_change"].drop("next_change").round(3).to_dict()}


# ------------------------------------------------------------------ (d) missing-value patterns
def missing_patterns(feat, pairs, fdir, pdir):
    cols = ["ncl_ratio", "ROA", "ROE", "EQ", "NTLNLSR", "ncl_change", "ncl_vol4", "asset_growth",
            "deposit_growth", "loan_growth", "equity_to_assets"]
    by_q = feat.groupby("quarter")[cols].apply(lambda d: d.isna().mean() * 100)
    by_q.to_csv(os.path.join(pdir, "eda_missing_by_quarter.csv"))
    by_size = feat.groupby("size_group", observed=False)[cols].apply(lambda d: d.isna().mean() * 100)
    by_size.to_csv(os.path.join(pdir, "eda_missing_by_size.csv"))
    pat = pairs[FIN].isna()
    combo = pat.apply(lambda r: " + ".join(c for c in FIN if r[c]) or "(complete)", axis=1)
    combos = combo.value_counts().rename("pairs").to_frame()
    combos["pct"] = combos["pairs"] / len(pairs) * 100
    combos.head(12).to_csv(os.path.join(pdir, "eda_missing_combinations.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    im = axes[0].imshow(by_q.T.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=max(5, by_q.to_numpy().max()))
    axes[0].set_yticks(range(len(cols)))
    axes[0].set_yticklabels([LABELS.get(c, {"EQ": "Equity (raw)"}.get(c, c)).split(" (")[0] if c != "EQ" else "Equity (raw)"
                             for c in cols], fontsize=9)
    axes[0].set_xticks(range(0, len(by_q), 2))
    axes[0].set_xticklabels(by_q.index[::2], rotation=60, fontsize=8.5)
    for i in range(by_q.shape[0]):
        for j in range(by_q.shape[1]):
            v = by_q.iloc[i, j]
            if v >= 1:
                axes[0].text(i, j, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                             color="white" if v > 50 else "black")
    fig.colorbar(im, ax=axes[0], label="% of bank-quarters missing")
    top = combos.head(7).iloc[::-1]
    axes[1].barh(range(len(top)), top["pct"], color="#c55a11")
    axes[1].set_yticks(range(len(top)))
    short = {"ncl_change": "change", "ncl_vol4": "volatility", "asset_growth": "assets g.", "deposit_growth": "deposits g.",
             "loan_growth": "loans g.", "equity_to_assets": "equity/assets"}
    lab = [" + ".join(short.get(w, w) for w in t.split(" + ")) for t in top.index]
    lab = [l.replace("change + volatility + assets g. + deposits g. + loans g.", "first quarter of a bank\n(change, volatility, growth)") for l in lab]
    axes[1].set_yticklabels(lab, fontsize=8.5)
    axes[1].set_xlabel("% of modeling pairs")
    for y, v in enumerate(top["pct"]):
        axes[1].text(v + 1, y, f"{v:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, 100)
    save(fig, fdir, "fig_eda_missing_patterns")
    return by_q, combos


# ------------------------------------------------------------------ (e) systematic outlier detection
def outliers_univariate(feat, pdir):
    rows = []
    for f in OUT:
        s = feat[f].dropna()
        z = (s - s.mean()) / s.std()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        rz = (s - med) / mad if mad > 0 else pd.Series(0.0, index=s.index)
        rows.append({"feature": f, "records": int(s.size), "skewness": float(s.skew()),
                     "zscore_gt3_pct": float((z.abs() > 3).mean() * 100),
                     "iqr_1.5_pct": float(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() * 100),
                     "iqr_3_pct": float(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean() * 100),
                     "robust_z_gt3.5_pct": float((rz.abs() > 3.5).mean() * 100),
                     "zscore_upper_fence": float(s.mean() + 3 * s.std()),
                     "iqr3_upper_fence": float(q3 + 3 * iqr), "p99": float(s.quantile(0.99))})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(pdir, "eda_outliers_univariate.csv"), index=False)
    return table


def outliers_multivariate(feat, fdir, pdir):
    snap = feat[(feat["quarter"] == "2026Q2") & (feat["LNLSGRJ"] > 0)].copy()
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(snap[OUT]))
    share = 0.02
    flags = pd.DataFrame(index=snap.index)
    flags["Isolation Forest"] = IsolationForest(n_estimators=500, contamination=share, random_state=SEED).fit_predict(X) == -1
    flags["LOF"] = LocalOutlierFactor(n_neighbors=35, contamination=share).fit_predict(X) == -1
    k = 10
    dist = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[0][:, -1]   # distance to the 10th neighbour
    flags["KNN distance"] = dist >= np.quantile(dist, 1 - share)
    min_samples = 2 * X.shape[1]                                     # rule of thumb: twice the dimensions
    kd = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1])
    eps = float(np.quantile(kd, 1 - share))                          # knee of the k-distance curve at the same share
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    flags["DBSCAN"] = db.labels_ == -1
    methods = list(flags.columns)
    overlap = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for a in methods:
        for b in methods:
            inter = (flags[a] & flags[b]).sum()
            union = (flags[a] | flags[b]).sum()
            overlap.loc[a, b] = inter / union if union else np.nan
    overlap.to_csv(os.path.join(pdir, "eda_outlier_method_overlap.csv"))
    nxt = snap["next_change"].abs()
    summary = []
    for m in methods:
        summary.append({"method": m, "banks_flagged": int(flags[m].sum()),
                        "next_abs_change_flagged": float(nxt[flags[m]].mean()),
                        "next_abs_change_others": float(nxt[~flags[m]].mean()),
                        "specialized_share_pct": float(snap.loc[flags[m], "SPECGRPDESC"].isin(
                            ["CREDIT-CARD SPECIALIZATION", "INTERNATIONAL SPECIALIZATION",
                             "OTHER SPECIALIZED UNDER 1 BILLION", "CONSUMER LENDING SPECIALIZATION"]).mean() * 100)})
    votes = flags.sum(axis=1)
    summary.append({"method": "Flagged by 2+ methods", "banks_flagged": int((votes >= 2).sum()),
                    "next_abs_change_flagged": float(nxt[votes >= 2].mean()),
                    "next_abs_change_others": float(nxt[votes < 2].mean()),
                    "specialized_share_pct": float(snap.loc[votes >= 2, "SPECGRPDESC"].isin(
                        ["CREDIT-CARD SPECIALIZATION", "INTERNATIONAL SPECIALIZATION",
                         "OTHER SPECIALIZED UNDER 1 BILLION", "CONSUMER LENDING SPECIALIZATION"]).mean() * 100)})
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(pdir, "eda_outliers_multivariate_methods.csv"), index=False)
    out = snap[["CERT", "NAME", "SPECGRPDESC", "size_group"]].join(flags)
    out["methods_flagging"] = votes
    out[votes > 0].to_csv(os.path.join(pdir, "eda_outliers_multivariate_flags_2026Q2.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    im = axes[0].imshow(overlap.to_numpy(dtype=float), cmap="Greens", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(methods)))
    axes[0].set_xticklabels(methods, rotation=25, ha="right")
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels(methods)
    for i in range(len(methods)):
        for j in range(len(methods)):
            axes[0].text(j, i, f"{overlap.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                         color="white" if overlap.iloc[i, j] > 0.6 else "black")
    axes[0].set_title("Overlap of flagged banks (Jaccard)", fontsize=11, loc="left")
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    s = summary.set_index("method")
    y = np.arange(len(s))
    axes[1].barh(y - 0.2, s["next_abs_change_flagged"], 0.4, color="#c55a11", label="Flagged banks")
    axes[1].barh(y + 0.2, s["next_abs_change_others"], 0.4, color="#9e9e9e", label="Other banks")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"{m} ({n})" for m, n in zip(s.index, s["banks_flagged"])], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Average absolute change in the ratio, 2026 Q2 to Q3 (pp)")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].set_title("Do flagged banks move more next quarter?", fontsize=11, loc="left")
    save(fig, fdir, "fig_eda_outlier_methods")
    return {"banks": int(len(snap)), "dbscan_eps": eps, "dbscan_min_samples": min_samples,
            "dbscan_clusters": int(len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)),
            "flagged_by_any": int((votes > 0).sum()), "flagged_by_all_four": int((votes == 4).sum()),
            "summary": summary.round(3).to_dict(orient="records")}


# ------------------------------------------------------------------ (f) clustering-based imputation
def cluster_imputation(pairs, pdir):
    """Same hidden-value protocol as step 7 (same seed and the same random draws, so the
    hidden cells are identical), now with peer-group and k-means cluster imputation."""
    train = pairs[pairs["split"] == "train"].reset_index(drop=True)
    X_train = train[FIN].to_numpy(dtype=float)
    groups_all = train[["size_group", "SPECGRPDESC"]].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    miss_rows = np.isnan(X_train).any(axis=1)
    complete = X_train[~miss_rows]
    groups_complete = groups_all[~miss_rows]
    patterns = np.isnan(X_train[miss_rows])
    pick = rng.choice(len(complete), 20000, replace=False)
    truth = complete[pick]
    g_truth = groups_complete[pick]
    mask = patterns[rng.integers(0, len(patterns), len(truth))]
    hidden = truth.copy()
    hidden[mask] = np.nan

    imputers = {
        "Median": lambda: SimpleImputer(strategy="median").fit(X_train).transform(hidden),
        "Peer-group median (size x specialization)": lambda: PeerGroupImputer().fit(X_train, groups_all).transform(hidden, g_truth),
        "K-means cluster median (k = 8)": lambda: ClusterImputer(k=8).fit(X_train).transform(hidden),
    }
    iqr_train = np.nanquantile(X_train, 0.75, axis=0) - np.nanquantile(X_train, 0.25, axis=0)
    acc = []
    for name, run in imputers.items():
        Xf = run()
        for j, f in enumerate(FIN):
            hid = mask[:, j]
            if hid.sum() < 50:
                continue
            err = Xf[hid, j] - truth[hid, j]
            acc.append({"feature": f, "imputer": name, "hidden_values": int(hid.sum()),
                        "MAE": np.mean(np.abs(err)), "median_abs_error": np.median(np.abs(err)),
                        "MAE_in_IQR": np.mean(np.abs(err)) / iqr_train[j],
                        "sd_imputed_over_sd_true": np.std(Xf[hid, j]) / np.std(truth[hid, j]),
                        "spearman_with_true": pd.Series(Xf[hid, j]).corr(pd.Series(truth[hid, j]), method="spearman")})
    acc = pd.DataFrame(acc)
    # the median rows must equal step 7's, which shows the hidden cells are the same
    old = pd.read_csv(os.path.join(pdir, "imputation_accuracy.csv"))
    m_new = acc[acc["imputer"] == "Median"].set_index("feature")["MAE"]
    m_old = old[old["imputer"] == "Median"].set_index("feature")["MAE"]
    same_mask = bool(np.allclose(m_new.sort_index(), m_old.reindex(m_new.index).sort_index()))
    combined = pd.concat([old, acc[acc["imputer"] != "Median"]], ignore_index=True)
    combined.to_csv(os.path.join(pdir, "imputation_accuracy_with_clustering.csv"), index=False)
    return combined, same_mask


def cluster_imputation_forecast(pairs, pdir):
    """Random forest with the draft settings (as in step 8's imputation check), with the
    two clustering imputers fitted on the training (or training + validation) rows."""
    p = pairs.copy()
    p["big_worse"] = (p["next_change"] >= 0.5).astype(int)
    train = p[p["split"] == "train"]
    val = p[p["split"] == "validation"]
    test = p[p["split"].isin(["test", "extra_2026Q3"])]
    trval = pd.concat([train, val])
    rows = []
    for name in ["Peer-group median (size x specialization)", "K-means cluster median (k = 8)"]:
        for stage, fit_df, ev in [("validation", train, val), ("test", trval, test)]:
            Xf, Xe = fit_df[FIN].to_numpy(float), ev[FIN].to_numpy(float)
            if name.startswith("Peer"):
                gf = fit_df[["size_group", "SPECGRPDESC"]].astype(str).to_numpy()
                ge = ev[["size_group", "SPECGRPDESC"]].astype(str).to_numpy()
                im = PeerGroupImputer().fit(Xf, gf)
                Xf, Xe = im.transform(Xf, gf), im.transform(Xe, ge)
            else:
                im = ClusterImputer(k=8).fit(Xf)
                Xf, Xe = im.transform(Xf), im.transform(Xe)
            m = RandomForestRegressor(n_estimators=300, min_samples_leaf=200, max_features=0.5,
                                      random_state=SEED, n_jobs=-1).fit(Xf, fit_df["next_change"])
            pred = ev["ncl_ratio"].to_numpy() + m.predict(Xe)
            y = ev["next_ratio"].to_numpy()
            rows.append({"variant": name, "stage": stage, "MAE": float(np.mean(np.abs(y - pred))),
                         "RMSE": float(np.sqrt(np.mean((y - pred) ** 2))),
                         "AP_big_worse": float(average_precision_score(ev["big_worse"], pred - ev["ncl_ratio"])),
                         "train_rows": len(fit_df)})
            print(f"  forecast check: {name} / {stage} done", flush=True)
    old = pd.read_csv(os.path.join(pdir, "imputation_forecast_effect.csv"))
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(os.path.join(pdir, "imputation_forecast_effect_with_clustering.csv"), index=False)
    return out


# ------------------------------------------------------------------ (g) prediction-point timeline
def availability_timeline(pdir, fdir):
    timing = pd.read_csv(os.path.join(pdir, "prediction_point_table.csv"),
                         parse_dates=["quarter_end", "call_report_due", "foreign_office_due",
                                      "prediction_point", "last_minutes_release"])
    man = pd.read_csv(os.path.join(pdir, "minutes_manifest.csv"), parse_dates=["release_date"])
    ex = timing[timing["feature_quarter"] == "2025Q2"].iloc[0]
    qstart = ex["quarter_end"] - pd.offsets.QuarterBegin(startingMonth=1)
    out_end = ex["quarter_end"] + pd.offsets.QuarterEnd(1)
    events = [(qstart, "Quarter t starts", "#7f7f7f")]
    for d in man.loc[man["release_date"].dt.to_period("Q").astype(str) == "2025Q2", "release_date"]:
        events.append((d, f"FOMC minutes\nreleased {d:%b %d}", "#c55a11"))
    events += [(ex["quarter_end"], "Quarter t ends\n(balance sheets dated)", "#1f4e79"),
               (ex["call_report_due"], "Call Reports due\n(+30 days)", "#1f4e79"),
               (ex["prediction_point"], "Prediction point\n(+60 days)", "#548235"),
               (out_end, "Quarter t+1 ends\n(outcome dated)", "#7f6000"),
               (out_end + pd.Timedelta(days=30), "Outcome filed\n(+30 days)", "#7f6000")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), gridspec_kw={"height_ratios": [1.15, 1]})
    ax = axes[0]
    t0 = events[0][0]
    ax.axhline(0, color="#444", lw=1)
    for i, (d, lab, c) in enumerate(events):
        x = (d - t0).days
        h = 1 if i % 2 == 0 else -1
        ax.plot([x, x], [0, 0.55 * h], color=c, lw=1.2)
        ax.scatter([x], [0], color=c, zorder=3, s=30)
        ax.text(x, 0.62 * h, lab, ha="center", va="bottom" if h > 0 else "top", fontsize=8.5, color=c)
    ax.axvspan((ex["prediction_point"] - t0).days, (out_end + pd.Timedelta(days=30) - t0).days, color="#548235", alpha=0.08)
    ax.text(((ex["prediction_point"] - t0).days + (out_end + pd.Timedelta(days=30) - t0).days) / 2, -1.45,
            "lead time for the analyst", ha="center", fontsize=9, color="#548235")
    ax.set_ylim(-1.7, 1.7)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Days after the start of quarter t (example: features for 2025 Q2, outcome 2025 Q3)")
    ax = axes[1]
    x = np.arange(len(timing))
    ax.bar(x, timing["days_minutes_before_point"], color="#c55a11")
    ax.axhline(60, color="#1f4e79", ls="--", lw=1)
    ax.text(-0.6, 112, "Dashed line: quarter end, 60 days before the point. Every bar above it means the\n"
            "minutes were public before the quarter ended.", ha="left", fontsize=8.5, color="#1f4e79")
    ax.set_ylim(0, 130)
    ax.set_xticks(x[::2])
    ax.set_xticklabels(timing["feature_quarter"][::2], rotation=0, fontsize=8.5)
    ax.set_ylabel("Days from last minutes used\nto the prediction point")
    save(fig, fdir, "fig_prediction_timeline")
    return {"min_days_minutes_before_point": int(timing["days_minutes_before_point"].min()),
            "all_minutes_released_before_quarter_end": bool((timing["last_minutes_release"] <= timing["quarter_end"]).all()),
            "minutes_released_after_qend_but_before_point_not_used": int(timing["minutes_released_after_qend_not_used"].sum())}


def main(project):
    pdir = os.path.join(project, "data", "processed")
    fdir = os.path.join(project, "figures")
    res = {}
    feat = load_panel(project)
    # Silver layer: the cleaned panel (types fixed, undefined ratios set to missing), saved as
    # Parquet, a compressed column format that keeps the data types
    silver = feat[["CERT", "NAME", "STALP", "BKCLASS", "SPECGRPDESC", "CB", "REPDTE", "quarter", "qnum",
                   "size_group", "ASSET", "DEP", "LNLSGRJ", "NCLNLS", "ncl_ratio", "EQ", "ROA", "ROE", "NTLNLSR"]].copy()
    silver["size_group"] = silver["size_group"].astype(str)
    silver.to_parquet(os.path.join(pdir, "fdic_panel_clean.parquet"), index=False)
    pairs = pd.read_csv(os.path.join(pdir, "bank_pairs_with_features.csv"))
    assert not feat.duplicated(["CERT", "quarter"]).any(), "duplicate bank-quarter keys"
    assert pairs["split"].isin(["train", "validation", "test", "extra_2026Q3"]).all()
    print("(a) numerical distributions", flush=True)
    num = numeric_distributions(feat, fdir, pdir)
    res["numeric"] = num[["n", "missing_pct", "median", "skewness", "zero_pct"]].round(3).to_dict(orient="index")
    print("(b) categorical distributions", flush=True)
    cat, assoc = categorical_distributions(feat, pairs, fdir, pdir)
    res["categorical"] = cat.round(3).to_dict(orient="records")
    res["associations"] = assoc.round(4).to_dict(orient="records")
    print("(c) correlations", flush=True)
    res["correlation"] = correlation_maps(pairs, fdir, pdir)
    print("(d) missing-value patterns", flush=True)
    by_q, combos = missing_patterns(feat, pairs, fdir, pdir)
    res["missing_combinations_top"] = combos.head(8).round(2).to_dict(orient="index")
    res["missing_by_quarter_max"] = by_q.max().round(2).to_dict()
    print("(e) outliers", flush=True)
    res["outliers_univariate"] = outliers_univariate(feat, pdir).round(3).to_dict(orient="records")
    res["outliers_multivariate"] = outliers_multivariate(feat, fdir, pdir)
    print("(f) clustering imputation", flush=True)
    acc, same = cluster_imputation(pairs, pdir)
    res["imputation_same_hidden_cells_as_step7"] = same
    res["imputation_accuracy"] = acc.round(4).to_dict(orient="records")
    fc = cluster_imputation_forecast(pairs, pdir)
    res["imputation_forecast"] = fc.round(4).to_dict(orient="records")
    print("(g) prediction-point timeline", flush=True)
    res["timeline"] = availability_timeline(pdir, fdir)
    with open(os.path.join(pdir, "results_step11.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    pd.set_option("display.width", 200)
    print(num.round(2).to_string())
    print(cat.round(2).to_string())
    print(assoc.round(4).to_string())
    print(json.dumps(res["correlation"], indent=1))
    print(combos.head(8).round(2).to_string())
    print(pd.DataFrame(res["outliers_univariate"]).to_string())
    print(json.dumps(res["outliers_multivariate"], indent=1, default=str))
    print("same hidden cells as step 7:", same)
    print(acc[acc["feature"].isin(["ncl_vol4", "ncl_change", "loan_growth"])].round(3).to_string())
    print(fc.round(4).to_string())
    print(res["timeline"])


if __name__ == "__main__":
    main(sys.argv[1])
