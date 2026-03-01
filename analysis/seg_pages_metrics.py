#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute per-(ts, seg_id) page-distribution metrics from a Segcache page CSV.

Expected columns in input CSV:
  ts, seg_id, page_idx, total_bytes, hot_bytes

Defaults (change if you like):
  IN_PATH  = /Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/page_analysis/page_new.csv
  OUT_PATH = /Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/page_analysis/segment_page_metrics.csv
"""

import os
import sys
import math
import argparse
from typing import Tuple
import numpy as np
import pandas as pd

# ---- Defaults for YOUR machine ----
IN_PATH  = "/Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/page_analysis/page_new.csv"
OUT_PATH = "/Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/page_analysis/segment_page_metrics.csv"

# ---------------- Metric helpers ----------------

def safe_sum(arr: np.ndarray) -> float:
    return float(np.nansum(arr))

def gini_coefficient(x: np.ndarray) -> float:
    """Gini on nonnegative vector x. Returns 0 if empty/all-zeros."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    x[x < 0] = 0.0
    if np.all(x == 0):
        return 0.0
    x.sort()
    n = x.size
    idx = np.arange(1, n + 1, dtype=float)
    g = (n + 1.0 - 2.0 * (np.sum((n - idx + 1.0) * x) / np.sum(x))) / n
    if g < 0.0: g = 0.0
    if g > 1.0: g = 1.0
    return float(g)

def top_k_share(x: np.ndarray, k: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    x[x < 0] = 0.0
    tot = float(x.sum())
    if tot <= 0.0:
        return 0.0
    k = max(1, min(int(k), x.size))
    return float(np.sort(x)[-k:].sum() / tot)

def hcn_prefix_count_for_target(x: np.ndarray, target_frac: float = 0.8) -> int:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x[x < 0] = 0.0
    if x.size == 0:
        return 0
    tot = float(x.sum())
    if tot <= 0.0:
        return 0
    x_sorted = np.sort(x)[::-1]
    cumsum = np.cumsum(x_sorted)
    cutoff = target_frac * tot
    idx = int(np.searchsorted(cumsum, cutoff, side="left"))
    return idx + 1  # convert index to count

def normalized_entropy(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    x[x < 0] = 0.0
    n = x.size
    if n <= 1:
        return 0.0
    tot = float(x.sum())
    if tot <= 0.0:
        return 0.0
    p = x / tot
    mask = p > 0
    H = float(-np.sum(p[mask] * np.log(p[mask])))
    Hmax = float(math.log(n)) if n > 1 else 0.0
    return float(H / Hmax) if Hmax > 0.0 else 0.0

def page_type_fracs(hot_bytes: np.ndarray, total_bytes: np.ndarray,
                    hot_thresh: float, cold_thresh: float) -> Tuple[float, float, float]:
    hb = np.asarray(hot_bytes, dtype=float)
    tb = np.asarray(total_bytes, dtype=float)
    n = hb.size
    if n == 0:
        return 0.0, 0.0, 0.0
    tb = np.where(np.isfinite(tb) & (tb > 0.0), tb, 1.0)  # treat zero/NaN as 1 to yield 0 ratio
    ratio = hb / tb
    ratio = np.clip(ratio, 0.0, 1.0)
    mostly_hot = int(np.sum(ratio >= hot_thresh))
    mostly_cold = int(np.sum(ratio <= cold_thresh))
    mixed = n - mostly_hot - mostly_cold
    return (mostly_hot / n, mixed / n, mostly_cold / n)

# --------------- Core computation ----------------

def compute_metrics(df: pd.DataFrame,
                    hot_thresh: float = 0.8,
                    cold_thresh: float = 0.2) -> pd.DataFrame:
    required = {"ts", "seg_id", "page_idx", "total_bytes", "hot_bytes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Input is missing required columns: " + ", ".join(sorted(missing)))

    rows = []
    for (ts, seg_id), g in df.groupby(["ts", "seg_id"], sort=False):
        x = g["hot_bytes"].to_numpy(dtype=float)
        n_pages = int(g.shape[0])
        tot_hot = safe_sum(x)

        gini = gini_coefficient(x)
        top10 = top_k_share(x, 10)
        k = max(1, int(math.ceil(0.10 * n_pages)))
        top10pct = top_k_share(x, k)
        hcn80 = hcn_prefix_count_for_target(x, 0.8)
        hcn80_frac = (hcn80 / n_pages) if n_pages > 0 else 0.0
        ent = normalized_entropy(x)
        ph, pm, pc = page_type_fracs(
            g["hot_bytes"].to_numpy(dtype=float),
            g["total_bytes"].to_numpy(dtype=float),
            hot_thresh, cold_thresh
        )

        rows.append({
            "ts": ts,
            "seg_id": seg_id,
            "num_pages": n_pages,
            "total_hot_bytes": tot_hot,
            "Gini_page_hotbytes": gini,
            "Top10_hotbytes_share": top10,
            "Top10pct_hotbytes_share": top10pct,
            "HCN80_pages": hcn80,
            "HCN80_pages_frac": hcn80_frac,
            "Entropy_hotbytes_norm": ent,
            "Pages_mostly_hot_frac": ph,
            "Pages_mixed_frac": pm,
            "Pages_mostly_cold_frac": pc,
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["ts", "seg_id"], kind="mergesort").reset_index(drop=True)
    return out

# -------------------- CLI ------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute Segcache page metrics per (ts, seg_id). "
                    "Defaults use your local input/output paths."
    )
    parser.add_argument("--in", dest="inp", default=IN_PATH,
                        help=f"Input CSV path (default: {IN_PATH})")
    parser.add_argument("--out", dest="out", default=OUT_PATH,
                        help=f"Output CSV path (default: {OUT_PATH})")
    parser.add_argument("--hot-thresh-hot", type=float, default=0.8,
                        help="Threshold for 'mostly hot' (default: 0.8)")
    parser.add_argument("--hot-thresh-cold", type=float, default=0.2,
                        help="Threshold for 'mostly cold' (default: 0.2)")
    args = parser.parse_args()

    inp = str(args.inp)
    out = str(args.out)

    if not os.path.exists(inp):
        sys.stderr.write(f"[error] Input file not found: {inp}\n")
        sys.stderr.write("        Tip: pass --in /path/to/page_new.csv\n")
        return 1

    try:
        df = pd.read_csv(inp)
    except Exception as e:
        sys.stderr.write(f"[error] Failed to read CSV: {e}\n")
        return 1

    try:
        res = compute_metrics(df, hot_thresh=args.hot_thresh_hot, cold_thresh=args.hot_thresh_cold)
    except Exception as e:
        sys.stderr.write(f"[error] Metric computation failed: {e}\n")
        return 1

    try:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        res.to_csv(out, index=False)
        print(f"✓ Wrote {len(res)} rows to {out}")
    except Exception as e:
        sys.stderr.write(f"[error] Failed to write output: {e}\n")
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())

