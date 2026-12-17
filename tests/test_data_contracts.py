"""Data checks on the saved files: the properties the report relies on.
They read the files in data/ and stop the build if a rerun ever breaks one of them.
Run from the project folder:  pytest -q tests
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "processed")
sys.path.insert(0, os.path.join(ROOT, "code"))
import bank_text_tools as btt  # noqa: E402

RAW = os.path.join(ROOT, "data", "fdic_raw", "fdic_panel_2021Q1_2026Q3.csv")
pytestmark = pytest.mark.skipif(not os.path.exists(RAW), reason="data folder not present")


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(RAW)


@pytest.fixture(scope="module")
def pairs():
    return pd.read_csv(os.path.join(P, "bank_pairs_with_features.csv"))


def test_raw_panel_shape_and_keys(raw):
    assert len(raw) == 107_268
    assert raw["REPDTE"].nunique() == 23
    assert not raw.duplicated(["CERT", "REPDTE"]).any()


def test_target_matches_its_two_parts(raw):
    ok = raw["LNLSGRJ"] > 0
    recomputed = raw.loc[ok, "NCLNLS"] / raw.loc[ok, "LNLSGRJ"] * 100
    assert np.allclose(recomputed, raw.loc[ok, "NCLNLSR"], atol=1e-9)


def test_zero_loan_records_report_ratio_zero(raw):
    """The API shows 0 when loans are zero: a disguised missing value (2,004 records in 2021 Q1-2026 Q2)."""
    window = raw[raw["REPDTE"] <= 20260630]
    zero = window["LNLSGRJ"] == 0
    assert zero.sum() == 2_004
    assert (window.loc[zero, "NCLNLSR"].fillna(0) == 0).all()


def test_pairs_are_exactly_one_quarter_apart(pairs):
    q = pd.PeriodIndex(pairs["quarter"], freq="Q")
    o = pd.PeriodIndex(pairs["outcome_q"], freq="Q")
    assert ((o - q).map(lambda d: d.n) == 1).all()
    assert (pairs["LNLSGRJ"] > 0).all()


def test_splits_are_in_time_order(pairs):
    last = pairs.groupby("split")["outcome_q"].agg(["min", "max"])
    assert last.loc["train", "max"] < last.loc["validation", "min"]
    assert last.loc["validation", "max"] < last.loc["test", "min"]
    assert last.loc["test", "max"] < last.loc["extra_2026Q3", "min"]
    assert pairs["split"].value_counts().to_dict() == {"train": 69_984, "validation": 17_514,
                                                       "test": 8_476, "extra_2026Q3": 4_188}


def test_stored_features_can_be_rebuilt_from_past_rows_only(raw, pairs):
    """Rebuild the features for 30 random banks from rows up to each quarter and compare."""
    rng = np.random.default_rng(6630)
    banks = rng.choice(pairs["CERT"].unique(), 30, replace=False)
    panel = raw[raw["CERT"].isin(banks)].rename(columns={"NCLNLSR": "ncl_ratio"})
    panel["REPDTE"] = pd.to_datetime(panel["REPDTE"].astype(str), format="%Y%m%d")
    panel["qnum"] = btt.quarter_number(panel["REPDTE"])
    panel.loc[~(panel["LNLSGRJ"] > 0), "ncl_ratio"] = np.nan
    stored = pairs[pairs["CERT"].isin(banks)].set_index(["CERT", "quarter"])
    for cert, quarter in stored.index[::7]:
        cut = pd.Period(quarter, "Q").end_time.normalize()
        past = panel[panel["REPDTE"] <= cut]                      # nothing after the feature quarter
        f = btt.add_bank_features(past)
        row = f[(f["CERT"] == cert) & (f["REPDTE"] == cut)].iloc[0]
        for col in ["ncl_change", "ncl_vol4", "worse_streak", "loan_growth", "equity_to_assets"]:
            a, b = row[col], stored.loc[(cert, quarter), col]
            assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b), (cert, quarter, col)


def test_text_features_use_only_minutes_released_by_the_prediction_point():
    timing = pd.read_csv(os.path.join(P, "prediction_point_table.csv"),
                         parse_dates=["quarter_end", "foreign_office_due", "prediction_point", "last_minutes_release"])
    assert (timing["last_minutes_release"] <= timing["quarter_end"]).all()
    assert (timing["prediction_point"] > timing["foreign_office_due"]).all()   # all Call Reports filed by then
    assert len(timing) == 22


def test_text_has_22_distinct_quarterly_values():
    text = pd.read_csv(os.path.join(P, "text_quarterly_all.csv"))
    assert text["release_q"].nunique() == 22
    assert text[["unc_per1k", "weak_adj_per1k", "credit_per1k", "fb_neg_share", "tfidf_svd2"]].notna().all().all()


def test_all_44_minutes_were_downloaded_and_hashed():
    man = pd.read_csv(os.path.join(P, "minutes_manifest.csv"))
    assert len(man) == 44
    assert man["sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    for f in man["file"]:
        assert os.path.exists(os.path.join(ROOT, "data", "minutes_raw", f))


def test_review_packets_hide_the_finbert_labels():
    """Reviewers must not see the label they are checking."""
    path = os.path.join(ROOT, "review_packets", "review_packet_reviewer_A.xlsx")
    cols = pd.read_excel(path, sheet_name="1_FinBERT").columns.str.lower()
    assert not any("fb" in c or "finbert" in c for c in cols)


def test_watchlist_scores_cover_only_test_quarters():
    path = os.path.join(P, "classifier_scores_test.csv")
    if not os.path.exists(path):
        pytest.skip("run step12 first")
    s = pd.read_csv(path)
    assert set(s["outcome_q"]) == {"2026Q1", "2026Q2", "2026Q3"}
    assert s["p_boosting"].between(0, 1).all()
