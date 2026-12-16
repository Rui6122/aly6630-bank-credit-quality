"""Helper functions for our ALY 6630 final project:
bank credit quality (FDIC BankFind) and FOMC minutes text.

The analysis notebook imports these functions, so each step there stays short.
Every function works on one small job and gets its inputs as parameters.
"""
import hashlib
import re
import time

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

FDIC_URL = "https://api.fdic.gov/banks/financials"
HEADERS = {"User-Agent": "Mozilla/5.0 (student course project)"}


# ---------------------------------------------------------------------------
# 1. Downloading the two public datasets
# ---------------------------------------------------------------------------
def download_fdic_quarter(repdte, fields, page_size=10000):
    """Return all FDIC financial records for one report date (YYYYMMDD).

    Requests pages of `page_size` rows and raises ValueError if the number of
    rows received differs from the total in the API metadata.
    """
    rows = []
    offset = 0
    total = None
    while True:
        params = {"filters": f"REPDTE:{repdte}", "fields": ",".join(fields),
                  "sort_by": "CERT", "sort_order": "ASC",
                  "limit": page_size, "offset": offset, "format": "json"}
        for attempt in range(5):
            response = requests.get(FDIC_URL, params=params, headers=HEADERS, timeout=60)
            if response.status_code == 200:
                break
            time.sleep(2 ** attempt)  # back off 1, 2, 4, 8, 16 s
        response.raise_for_status()
        result = response.json()
        total = result["meta"]["total"]
        batch = [item["data"] for item in result["data"]]
        if len(batch) == 0:
            break
        rows.extend(batch)
        offset += len(batch)
        if offset >= total:
            break
    if len(rows) != total:
        raise ValueError(f"{repdte}: got {len(rows)} rows, but the API reported {total}")
    return pd.DataFrame(rows)


def download_minutes(url, save_path):
    """Save one minutes page to `save_path`; return its SHA-256 hex digest."""
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(response.content)
    return hashlib.sha256(response.content).hexdigest()


# ---------------------------------------------------------------------------
# 2. Text cleaning for the minutes
# ---------------------------------------------------------------------------
# Five 2021 minutes say "Current Economic Conditions", the others "Current Conditions"
START_HEADING = re.compile(r"^participants' views on current (economic )?conditions "
                           r"and the economic outlook", re.IGNORECASE)
END_HEADING = "committee policy action"   # also matches "Committee Policy Actions"


def clean_text(text):
    """Straighten curly quotes, replace non-breaking spaces, collapse white space."""
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def extract_outlook_section(html):
    """Return the text of the section 'Participants' Views on Current Conditions
    and the Economic Outlook' from one minutes page, plus the number of
    paragraphs kept. Returns ("", 0) if the section headings are not found."""
    soup = BeautifulSoup(html, "lxml")
    article = soup.find(id="article") or soup
    paragraphs = [clean_text(p.get_text(" ")) for p in article.find_all("p")]
    start, end = None, None
    for i, p in enumerate(paragraphs):
        if start is None and START_HEADING.match(p):
            start = i
        elif start is not None and p.lower().startswith(END_HEADING):
            end = i
            break
    if start is None or end is None:
        return "", 0
    kept = paragraphs[start:end]
    # drop the heading text from the first paragraph
    kept[0] = START_HEADING.sub("", kept[0]).strip()
    kept = [p for p in kept if p]
    return " ".join(kept), len(kept)


def count_words(text):
    """Count words (letters, with an optional apostrophe or hyphen inside)."""
    return len(re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", text))


def split_sentences(text):
    """Split text into sentences at '.', '?' or '!' followed by a capital letter.
    'U.S.' is protected first so it does not end a sentence."""
    protected = text.replace("U.S.", "US")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(])", protected)
    return [p.strip() for p in parts if len(p.split()) >= 3]


NEGATION_WORDS = {"not", "no", "less", "lower", "reduced", "diminished",
                  "without", "little", "fewer", "eased", "receded"}


def find_term_matches(sentence, terms, window=3):
    """Find dictionary words in one sentence.
    Returns a list of (word, negated) pairs. A match counts as 'negated' when
    one of NEGATION_WORDS appears in the `window` words before it, for example
    'less uncertainty' or 'no signs of weakening'."""
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", sentence.lower())
    matches = []
    for i, w in enumerate(words):
        if w in terms:
            before = words[max(0, i - window):i]
            matches.append((w, any(b in NEGATION_WORDS for b in before)))
    return matches


CREDIT_WORDS = {"credit", "lending", "loan", "loans"}
TIGHT_WORDS = {"tight", "tighter", "tightened", "tightening", "restrictive",
               "stringent", "constrained", "constraints", "limited", "reduced"}


def is_credit_constraint_sentence(sentence):
    """True when a sentence mentions credit or lending AND a tightness word,
    e.g. 'banks tightened lending standards'."""
    words = set(re.findall(r"[a-z]+", sentence.lower()))
    return bool(words & CREDIT_WORDS) and bool(words & TIGHT_WORDS)


# ---------------------------------------------------------------------------
# 3. Bank panel helpers
# ---------------------------------------------------------------------------
# FDIC Quarterly Banking Profile asset-size groups (ASSET is in $ thousands)
SIZE_BINS = [0, 100_000, 1_000_000, 10_000_000, 250_000_000, np.inf]
SIZE_LABELS = ["<$100M", "$100M-$1B", "$1B-$10B", "$10B-$250B", ">$250B"]


def size_group(assets_thousands):
    """Put each bank-quarter into one of the five FDIC asset-size groups."""
    return pd.cut(assets_thousands, bins=SIZE_BINS, labels=SIZE_LABELS, right=False)


def quarter_number(dates):
    """Turn quarter-end dates into a running quarter count (2021Q1 = 8084, ...)
    so 'next quarter' is simply +1."""
    return dates.dt.year * 4 + (dates.dt.month - 1) // 3


def add_bank_features(panel):
    """Add history-based features for each bank (CERT). Every feature uses
    only the current and earlier quarters, never later ones.
    Changes are computed only between back-to-back quarters."""
    df = panel.sort_values(["CERT", "REPDTE"]).copy()
    g = df.groupby("CERT")
    back_to_back = (df["qnum"] - g["qnum"].shift(1)) == 1
    ratio = df["ncl_ratio"]

    df["ncl_change"] = (ratio - g["ncl_ratio"].shift(1)).where(back_to_back)
    # volatility: standard deviation of the last four quarterly ratios
    four_in_a_row = (df["qnum"] - g["qnum"].shift(3)) == 3
    df["ncl_vol4"] = g["ncl_ratio"].transform(lambda s: s.rolling(4).std()).where(four_in_a_row)
    # number of consecutive quarters (up to now) in which the ratio went up
    went_up = (df["ncl_change"] > 0).astype(int)
    run_id = (went_up == 0).groupby(df["CERT"]).cumsum()
    df["worse_streak"] = went_up.groupby([df["CERT"], run_id]).cumsum()

    for col, name in [("ASSET", "asset_growth"), ("DEP", "deposit_growth"),
                      ("LNLSGRJ", "loan_growth")]:
        prev = g[col].shift(1)
        df[name] = ((df[col] - prev) / prev * 100).where(back_to_back & (prev > 0))
    df["equity_to_assets"] = df["EQ"] / df["ASSET"] * 100
    df["loans_to_assets"] = df["LNLSGRJ"] / df["ASSET"] * 100
    df["deposits_to_assets"] = df["DEP"] / df["ASSET"] * 100
    df["log_assets"] = np.log(df["ASSET"].where(df["ASSET"] > 0))

    # outcome: next quarter's ratio, only when the next report is exactly one
    # quarter later and both loan denominators are positive
    next_q = g["qnum"].shift(-1)
    next_ratio = g["ncl_ratio"].shift(-1)
    next_den = g["LNLSGRJ"].shift(-1)
    ok = (next_q - df["qnum"] == 1) & (df["LNLSGRJ"] > 0) & (next_den > 0)
    df["next_ratio"] = next_ratio.where(ok)
    df["next_change"] = (df["next_ratio"] - df["ncl_ratio"]).where(ok)
    return df


def macro_quarterly(macro_dir):
    """Quarterly macroeconomic features from the five FRED files in `macro_dir`.
    Each value for quarter t uses data up to the end of quarter t only (quarterly
    averages of monthly and daily series; GDP growth from quarter t-1 to t, annualized)."""
    def q_avg(sid):
        s = pd.read_csv(f"{macro_dir}/{sid}.csv", parse_dates=["observation_date"])
        s[sid] = pd.to_numeric(s[sid], errors="coerce")           # empty cells = holidays
        return s.groupby(s["observation_date"].dt.to_period("Q"))[sid].mean()
    m = pd.concat([q_avg(s) for s in ["UNRATE", "GDPC1", "FEDFUNDS", "T10Y2Y", "BAA10Y"]], axis=1)
    out = pd.DataFrame(index=m.index)
    out["unemp"] = m["UNRATE"]
    out["unemp_change"] = m["UNRATE"].diff()
    out["gdp_growth"] = ((m["GDPC1"] / m["GDPC1"].shift(1)) ** 4 - 1) * 100
    out["fedfunds"] = m["FEDFUNDS"]
    out["term_spread"] = m["T10Y2Y"]
    out["credit_spread"] = m["BAA10Y"]
    out.index = out.index.astype(str)
    return out


def sector_ratio(df, by=None):
    """Industry noncurrent ratio = total noncurrent loans / total adjusted loans
    x 100. Summing balances weights each bank by the size of its loan book."""
    keys = ["REPDTE"] + ([by] if by else [])
    sums = df.groupby(keys, observed=True)[["NCLNLS", "LNLSGRJ"]].sum()
    return (sums["NCLNLS"] / sums["LNLSGRJ"] * 100).rename("sector_ratio").reset_index()


# ---------------------------------------------------------------------------
# Quick self-check. Runs only when this file is executed directly
# (python code/bank_text_tools.py); importing the module skips it.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    s = "The U.S. outlook was uncertain. Banks tightened lending standards. Ok."
    sentences = split_sentences(s)
    assert sentences == ["The US outlook was uncertain.", "Banks tightened lending standards."]
    assert find_term_matches("less uncertainty than before", {"uncertainty"}) == [("uncertainty", True)]
    assert is_credit_constraint_sentence(sentences[1])
    print("bank_text_tools self-check passed:", sentences)
