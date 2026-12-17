"""Unit tests for the helper functions in code/bank_text_tools.py and the price-context
rule in code/step2_text.py. Each test builds a tiny input by hand, so the expected answer
can be checked by reading the test.
Run from the project folder:  pytest -q tests
"""
import ast
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import bank_text_tools as btt  # noqa: E402


# ------------------------------------------------------------------ text cleaning
def test_clean_text_straightens_quotes_and_spaces():
    assert btt.clean_text("Participants’  views\xa0on “prices” ") == "Participants' views on \"prices\""


def test_split_sentences_keeps_us_together_and_drops_fragments():
    out = btt.split_sentences("The U.S. economy grew. Inflation was high and rising. Ok.")
    assert out == ["The US economy grew.", "Inflation was high and rising."]   # "Ok." has < 3 words


def test_count_words_handles_hyphens_and_apostrophes():
    assert btt.count_words("Longer-run goals weren't met in 2023.") == 5


# ------------------------------------------------------------------ dictionary rules
def test_negation_within_three_words_is_flagged():
    assert btt.find_term_matches("there was less uncertainty about the outlook", {"uncertainty"}) == [("uncertainty", True)]


def test_negation_further_away_is_not_flagged():
    s = "no participant expected that the outlook would face uncertainty"
    assert btt.find_term_matches(s, {"uncertainty"}) == [("uncertainty", False)]


def test_credit_constraint_needs_both_word_types():
    assert btt.is_credit_constraint_sentence("Banks tightened lending standards for loans.") is True
    assert btt.is_credit_constraint_sentence("Credit demand was strong.") is False          # no tightness word
    assert btt.is_credit_constraint_sentence("Financial conditions were tight.") is False   # no credit word


def _load_price_rule():
    """Take PRICE_WORDS and near_price_word from step2_text.py without running the script."""
    tree = ast.parse(open(os.path.join(ROOT, "code", "step2_text.py"), encoding="utf-8").read())
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PRICE_WORDS" for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "near_price_word")]
    env = {"re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "step2_text", "exec"), env)
    return env["near_price_word"]


def test_price_context_rule():
    near = _load_price_rule()
    assert near("inflation had slowed further", "slowed") is True             # good news, not weakening
    assert near("job gains slowed in recent months", "slowed") is False       # real weakening


# ------------------------------------------------------------------ bank panel helpers
def test_quarter_number_steps_by_one():
    d = pd.Series(pd.to_datetime(["2021-03-31", "2021-06-30", "2022-03-31"]))
    assert btt.quarter_number(d).tolist() == [8084, 8085, 8088]


def test_size_group_boundaries():
    # ASSET is in $ thousands; the lower bound belongs to the group (right=False)
    g = btt.size_group(pd.Series([99_999, 100_000, 1_000_000, 300_000_000]))
    assert g.astype(str).tolist() == ["<$100M", "$100M-$1B", "$1B-$10B", ">$250B"]


def _toy_panel():
    """One bank with five quarters and a missing report in the fourth quarter."""
    q = pd.to_datetime(["2021-03-31", "2021-06-30", "2021-09-30", "2022-03-31", "2022-06-30"])
    df = pd.DataFrame({"CERT": 1, "REPDTE": q, "ncl_ratio": [1.0, 1.5, 2.0, 1.0, 1.2],
                       "ASSET": [100.0, 110.0, 121.0, 130.0, 130.0], "DEP": 80.0, "LNLSGRJ": [50.0, 55.0, 60.0, 60.0, 0.0],
                       "EQ": 10.0})
    df["qnum"] = btt.quarter_number(df["REPDTE"])
    return df


def test_changes_only_between_back_to_back_quarters():
    f = btt.add_bank_features(_toy_panel())
    assert np.isnan(f["ncl_change"].iloc[0])                       # first quarter: no history
    assert f["ncl_change"].iloc[1] == pytest.approx(0.5)
    assert np.isnan(f["ncl_change"].iloc[3])                       # 2021Q4 missing: no change across the gap
    assert f["asset_growth"].iloc[1] == pytest.approx(10.0)


def test_streak_counts_consecutive_increases():
    f = btt.add_bank_features(_toy_panel())
    assert f["worse_streak"].tolist()[:3] == [0, 1, 2]


def test_features_do_not_use_the_future():
    """Changing a later quarter must not change any feature of an earlier quarter."""
    base = btt.add_bank_features(_toy_panel())
    p = _toy_panel()
    p.loc[2, "ncl_ratio"] = 9.9                                    # change 2021Q3 only
    alt = btt.add_bank_features(p)
    cols = ["ncl_change", "ncl_vol4", "worse_streak", "asset_growth", "loan_growth", "equity_to_assets"]
    pd.testing.assert_frame_equal(base.loc[:1, cols], alt.loc[:1, cols])


def test_outcome_needs_next_quarter_and_positive_loans():
    f = btt.add_bank_features(_toy_panel())
    assert f["next_ratio"].iloc[0] == pytest.approx(1.5)
    assert np.isnan(f["next_ratio"].iloc[2])                       # next report is two quarters later
    assert np.isnan(f["next_ratio"].iloc[3])                       # next quarter has zero loans


def test_sector_ratio_weights_by_loans():
    df = pd.DataFrame({"REPDTE": ["q", "q"], "NCLNLS": [1.0, 9.0], "LNLSGRJ": [100.0, 900.0]})
    assert btt.sector_ratio(df)["sector_ratio"].item() == pytest.approx(1.0)   # (1+9)/(100+900)*100
