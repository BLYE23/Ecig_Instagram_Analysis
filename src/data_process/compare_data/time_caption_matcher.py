#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
time_caption_matcher.py

Match two datasets using **time proximity + caption similarity** only.

Usage example:
  python time_caption_matcher.py \
    --a_csv mcl_prepped.csv --a_time created_time --a_caption caption_text --a_id id \
    --b_csv mw_prepped.csv  --b_time published_time --b_caption caption --b_id "Document ID" \
    --time_tolerance 900 --cap_thresh 0.72 --topk_per_a 5 --out matched_pairs.csv
"""

import re
import sys
import argparse
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------- Text processing ----------------------

URL_RE = re.compile(r'https?://\S+')
MENTION_HASHTAG_RE = re.compile(r'[@#]\w+')
NON_ALNUM_RE = re.compile(r'[^a-z0-9]+', re.IGNORECASE)


def _as_str(x) -> str:
    if isinstance(x, str):
        return x
    if pd.isna(x):
        return ""
    return str(x)


def normalize_text(text: str) -> str:
    """Lowercase, drop URLs/mentions/hashtags, collapse spaces."""
    text = _as_str(text).strip().lower()
    text = URL_RE.sub(' ', text)
    text = MENTION_HASHTAG_RE.sub(' ', text)
    text = NON_ALNUM_RE.sub(' ', text)
    return ' '.join(t for t in text.split() if t)


def tokenize(text: str) -> List[str]:
    return normalize_text(text).split()


def jaccard(a: List[str], b: List[str]) -> float:
    if not a and not b:
        return 1.0
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def difflib_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, _as_str(a).strip().lower(),
                           _as_str(b).strip().lower()).ratio()


def caption_similarity(a: str, b: str) -> float:
    toks_a, toks_b = tokenize(a), tokenize(b)
    j = jaccard(toks_a, toks_b)
    d = difflib_ratio(a, b)
    return 0.6 * d + 0.4 * j


# ---------------------- Time handling ----------------------

def parse_time_series(s: pd.Series,
                      tz: Optional[str] = None,
                      offset_seconds: int = 0) -> pd.Series:
    """
    Parse a time series robustly.
    - If timestamps are timezone-aware, convert to UTC.
    - If naive and tz is provided, localize to tz then convert to UTC.
    - If naive and tz not provided, treat as UTC.
    - Apply optional offset (seconds) after conversion.
    """
    ts = pd.to_datetime(s, errors='coerce', utc=True)
    if tz is not None:
        # re-parse without forcing UTC to localize properly
        ts_local = pd.to_datetime(s, errors='coerce')
        # For older pandas, tz_localize may not support `errors=`; keep it simple and safe:
        ts_local = ts_local.dt.tz_localize(tz, nonexistent='NaT', ambiguous='NaT')
        ts = ts_local.dt.tz_convert('UTC')
    if offset_seconds:
        ts = ts + pd.to_timedelta(offset_seconds, unit='s')
    return ts


# ---------------------- Matching core ----------------------

def generate_candidates(times_a: pd.Series,
                        times_b: pd.Series,
                        tol_seconds: int) -> List[Tuple[int, np.ndarray]]:
    """
    For each index i in A, return candidate indices j in B where
    |t_a - t_b| <= tol_seconds.
    Implemented via binary search on sorted B times.
    """
    # Convert Series -> int64 nanoseconds arrays
    a_vals = times_a.astype('int64').to_numpy()
    b_vals = times_b.astype('int64').to_numpy()

    order_b = np.argsort(b_vals)
    b_sorted = b_vals[order_b]

    out = []
    half_window = np.int64(tol_seconds) * np.int64(1_000_000_000)

    for i, ta in enumerate(a_vals):
        if pd.isna(times_a.iloc[i]):
            out.append((i, np.array([], dtype=int)))
            continue
        lower = ta - half_window
        upper = ta + half_window
        left = np.searchsorted(b_sorted, lower, side='left')
        right = np.searchsorted(b_sorted, upper, side='right')
        if right > left:
            cand_sorted_pos = np.arange(left, right, dtype=int)
            cand_orig_idx = order_b[cand_sorted_pos]
            out.append((i, cand_orig_idx))
        else:
            out.append((i, np.array([], dtype=int)))
    return out


def greedy_one_to_one(df_pairs: pd.DataFrame,
                      score_col: str = 'score') -> pd.DataFrame:
    """
    From candidate pairs with scores, pick a 1-1 assignment:
    - Sort by score desc, then by |time_delta| asc.
    - Iterate and keep first unseen A and B indices.
    """
    if df_pairs.empty:
        return df_pairs

    df_pairs = df_pairs.sort_values([score_col, 'abs_time_delta_sec'],
                                    ascending=[False, True]).copy()
    used_a, used_b = set(), set()
    keep_rows = []
    for row in df_pairs.itertuples():
        if (row.a_idx in used_a) or (row.b_idx in used_b):
            continue
        used_a.add(row.a_idx)
        used_b.add(row.b_idx)
        keep_rows.append(row.Index)
    return df_pairs.loc[keep_rows].copy()


def match_time_caption(df_a: pd.DataFrame,
                       df_b: pd.DataFrame,
                       a_time_col: str,
                       a_caption_col: str,
                       b_time_col: str,
                       b_caption_col: str,
                       a_id_col: Optional[str] = None,
                       b_id_col: Optional[str] = None,
                       a_tz: Optional[str] = None,
                       b_tz: Optional[str] = None,
                       a_offset: int = 0,
                       b_offset: int = 0,
                       tol_seconds: int = 900,
                       cap_thresh: float = 0.72,
                       topk_per_a: Optional[int] = None) -> pd.DataFrame:
    """Return matched pairs with scores and merged context."""
    # Parse times to UTC
    t_a = parse_time_series(df_a[a_time_col], tz=a_tz, offset_seconds=a_offset)
    t_b = parse_time_series(df_b[b_time_col], tz=b_tz, offset_seconds=b_offset)

    # Prepare captions (numpy arrays for speed)
    cap_a = df_a[a_caption_col].fillna("").astype(str).to_numpy()
    cap_b = df_b[b_caption_col].fillna("").astype(str).to_numpy()

    # Candidate generation by time window
    candidates = generate_candidates(t_a, t_b, tol_seconds=tol_seconds)

    rows = []
    for i, cand_js in candidates:
        if cand_js.size == 0:
            continue

        # Optionally preselect top-K nearest in time before scoring captains
        if topk_per_a is not None and cand_js.size > topk_per_a:
            ta_ns = int(t_a.iloc[i].value)  # single Timestamp -> ns int
            tb_ns = t_b.iloc[cand_js].astype('int64').to_numpy()  # Series -> ns int array
            delta = np.abs((tb_ns - ta_ns) / 1_000_000_000)  # seconds
            nearest_idx = np.argsort(delta)[:topk_per_a]
            cand_js = cand_js[nearest_idx]

        for j in cand_js:
            score = caption_similarity(cap_a[i], cap_b[j])
            if score >= cap_thresh:
                # compute absolute time delta (seconds)
                time_delta_sec = float(abs((t_a.iloc[i] - t_b.iloc[j]).total_seconds()))
                rows.append((i, j, score, time_delta_sec))

    if not rows:
        return pd.DataFrame(
            columns=['a_idx', 'b_idx', 'score', 'time_delta_sec', 'abs_time_delta_sec']
        )

    pairs = pd.DataFrame(rows, columns=['a_idx', 'b_idx', 'score', 'time_delta_sec'])
    pairs['abs_time_delta_sec'] = pairs['time_delta_sec'].abs()

    best = greedy_one_to_one(pairs, score_col='score')

    out = best.copy()
    # attach IDs if provided
    if a_id_col and a_id_col in df_a.columns:
        out['a_id'] = df_a[a_id_col].iloc[out['a_idx']].values
    else:
        out['a_id'] = out['a_idx']

    if b_id_col and b_id_col in df_b.columns:
        out['b_id'] = df_b[b_id_col].iloc[out['b_idx']].values
    else:
        out['b_id'] = out['b_idx']

    # attach readable times & captions for audit
    out['a_time'] = t_a.iloc[out['a_idx']].dt.strftime('%Y-%m-%d %H:%M:%S%z').values
    out['b_time'] = t_b.iloc[out['b_idx']].dt.strftime('%Y-%m-%d %H:%M:%S%z').values
    out['a_caption'] = df_a[a_caption_col].iloc[out['a_idx']].values
    out['b_caption'] = df_b[b_caption_col].iloc[out['b_idx']].values

    # final ordering: best score first, then smallest time gap
    return out.sort_values(['score', 'abs_time_delta_sec'],
                           ascending=[False, True]).reset_index(drop=True)


# ---------------------- CLI ----------------------

def main():
    ap = argparse.ArgumentParser(
        description="Match two CSVs using time + caption similarity only.")
    ap.add_argument("--a_csv", required=True, help="Path to dataset A CSV")
    ap.add_argument("--b_csv", required=True, help="Path to dataset B CSV")
    ap.add_argument("--a_time", required=True, help="Time column in A")
    ap.add_argument("--a_caption", required=True, help="Caption column in A")
    ap.add_argument("--b_time", required=True, help="Time column in B")
    ap.add_argument("--b_caption", required=True, help="Caption column in B")
    ap.add_argument("--a_id", default=None, help="Optional ID column for A")
    ap.add_argument("--b_id", default=None, help="Optional ID column for B")
    ap.add_argument("--a_tz", default=None,
                    help="Timezone for A naive times (e.g., America/New_York)")
    ap.add_argument("--b_tz", default=None,
                    help="Timezone for B naive times")
    ap.add_argument("--a_offset", type=int, default=0,
                    help="Seconds to shift A times")
    ap.add_argument("--b_offset", type=int, default=0,
                    help="Seconds to shift B times")
    ap.add_argument("--time_tolerance", type=int, default=900,
                    help="Time tolerance in seconds (default 900 = ±15min)")
    ap.add_argument("--cap_thresh", type=float, default=0.72,
                    help="Caption similarity threshold (default 0.72)")
    ap.add_argument("--topk_per_a", type=int, default=None,
                    help="Optional: limit candidates per A to top-K nearest in time")
    ap.add_argument("--out", required=True, help="Output CSV path")
    args = ap.parse_args()

    df_a = pd.read_csv(args.a_csv)
    df_b = pd.read_csv(args.b_csv)

    out = match_time_caption(
        df_a, df_b,
        a_time_col=args.a_time,
        a_caption_col=args.a_caption,
        b_time_col=args.b_time,
        b_caption_col=args.b_caption,
        a_id_col=args.a_id,
        b_id_col=args.b_id,
        a_tz=args.a_tz,
        b_tz=args.b_tz,
        a_offset=args.a_offset,
        b_offset=args.b_offset,
        tol_seconds=args.time_tolerance,
        cap_thresh=args.cap_thresh,
        topk_per_a=args.topk_per_a,
    )
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} matches to {args.out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
