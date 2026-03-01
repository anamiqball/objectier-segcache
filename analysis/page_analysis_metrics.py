#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Segcache page/segment hotness analysis

Inputs (CSV):
  - seg_new.csv  (segment-level per-epoch stats; must include ASFC bins)
  - page_new.csv (page-level per-epoch stats; typically already filtered to top-3 segments by total ASFC per epoch)

What this script does:
  1) Selects ~7 evenly-spaced epochs (ts) from all available epochs.
  2) For each selected ts:
       - Picks the top-3 segments by total ASFC **from seg_new.csv** (to stay consistent).
       - Computes metrics that quantify skew at segment level (items/bytes) and page level.
       - Builds heatmaps:
           a) Segment-level composition heatmap (uses bin counts from seg CSV).
           b) Top-10 pages per selected segment (by page sum_asfc): hot vs cold item mosaic grids.

Outputs (in --outdir):
  - metrics_summary.csv : one row per (ts, seg_id) with all metrics
  - PNGs:
      seg_{ts}_{seg}.png : segment bin-composition mosaic
      pages_{ts}_{seg}.png : grid of top-10 pages mosaic (hot vs cold items)

Usage:
  python3 page_analysis_metrics.py \
      --seg seg_new.csv \
      --page page_new.csv \
      --outdir out \
      --topS 3 \
      --kts 7
"""

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------- Utility metrics -----------------------

def gini(values: np.ndarray) -> float:
    """Gini coefficient for non-negative values."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    x = x[x >= 0]
    if x.size == 0:
        return 0.0
    if np.allclose(x.sum(), 0.0):
        return 0.0
    sorted_x = np.sort(x)
    n = len(sorted_x)
    g = 1.0 + 1.0/n - 2.0 * np.sum((np.arange(1, n+1) * sorted_x)) / (n * sorted_x.sum())
    return float(max(0.0, min(1.0, g)))


def entropy(values: np.ndarray) -> float:
    """Shannon entropy of distribution; returns value in nats (not normalized)."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    x = x[x > 0]
    if x.size == 0:
        return 0.0
    p = x / x.sum()
    return float(-(p * np.log(p)).sum())


def coverage_k(values: np.ndarray, frac: float = 0.8) -> int:
    """Minimum number of largest entries needed to cover `frac` of total."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    x = x[x >= 0]
    tot = x.sum()
    if tot <= 0:
        return 0
    x_sorted = np.sort(x)[::-1]
    cum = np.cumsum(x_sorted)
    k = int(np.searchsorted(cum, frac*tot, side="left")) + 1
    return int(min(k, len(x_sorted)))


# ----------------------- Selection helpers -----------------------

def pick_even_ts(ts_list: List[int], k: int) -> List[int]:
    """Pick ~k evenly spaced timestamps from a sorted unique list."""
    if not ts_list:
        return []
    if len(ts_list) <= k:
        return ts_list
    idx = np.linspace(0, len(ts_list)-1, num=k, dtype=int)
    chosen = sorted({int(ts_list[i]) for i in idx})
    return chosen


def top_segments_by_total_asfc(seg_ts_df: pd.DataFrame, topn: int = 3) -> List[int]:
    """Return top-N segment ids by sum_asfc at this ts (seg-level CSV)."""
    if seg_ts_df.empty:
        return []
    return seg_ts_df.sort_values("sum_asfc", ascending=False)["seg_id"].head(topn).astype(int).tolist()


# ----------------------- Heatmap builders -----------------------

BIN_ORDER = ["bin0","bin1","bin2_3","bin4_7","bin8_15","bin16_31","bin32_63","bin64_127","bin128_255"]

def segment_mosaic(ax, seg_row: pd.Series, total_blocks: int = 1000, ncols: int = 50):
    """
    Draw a mosaic where the composition across ASFC bins is visualized.
    - total_blocks: fixed number of tiles to render (proportional allocation by bin shares)
    - ncols: number of columns in the mosaic grid
    """
    counts = np.array([seg_row.get(b, 0) for b in BIN_ORDER], dtype=float)
    total_items = seg_row.get("item_count", counts.sum())
    if total_items is None or np.isnan(total_items) or total_items <= 0:
        ax.imshow(np.zeros((1,1)), aspect='auto')
        ax.set_xticks([]); ax.set_yticks([])
        return

    shares = counts / (counts.sum() if counts.sum() > 0 else 1.0)
    # proportional tiles, fixed canvas:
    raw = shares * total_blocks
    tiles = np.floor(raw).astype(int)
    # distribute remainder fairly
    diff = total_blocks - tiles.sum()
    if diff != 0:
        rema = raw - tiles
        order = np.argsort(rema)[::-1]
        for i in range(abs(int(diff))):
            idx = order[i % len(order)]
            tiles[idx] += 1 if diff > 0 else -1
            tiles[idx] = max(0, tiles[idx])

    bin_ids = np.concatenate([np.full(t, bi) for bi, t in enumerate(tiles)]) if tiles.sum() > 0 else np.zeros(1, dtype=int)
    nrows = int(math.ceil(bin_ids.size / ncols))
    grid = np.zeros((nrows, ncols), dtype=int)
    grid.flat[:bin_ids.size] = bin_ids

    ax.imshow(grid, aspect='auto')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"seg {int(seg_row['seg_id'])} — items≈{int(total_items):,}", fontsize=10)


def page_mosaic(ax, item_count: int, hot_item_count: int, total_blocks_cap: int = 400, ncols: int = 20):
    """
    Draw a page mosaic showing hot vs cold items using item counts.
    - We render up to total_blocks_cap tiles; if item_count is larger, we scale proportionally.
    """
    ic = max(0, int(item_count))
    hc = max(0, int(hot_item_count))
    hc = min(hc, ic)

    if ic == 0:
        ax.imshow(np.zeros((1,1)), aspect='auto')
        ax.set_xticks([]); ax.set_yticks([])
        return

    tiles = min(ic, total_blocks_cap)
    hot_tiles = int(round(hc * (tiles / ic)))
    cold_tiles = tiles - hot_tiles

    vec = np.concatenate([np.ones(hot_tiles, dtype=int), np.zeros(cold_tiles, dtype=int)])
    nrows = int(math.ceil(tiles / ncols))
    grid = np.zeros((nrows, ncols), dtype=int)
    grid.flat[:tiles] = vec

    ax.imshow(grid, aspect='auto')
    ax.set_xticks([]); ax.set_yticks([])


# ----------------------- Metric computation -----------------------

def compute_segment_metrics_from_pages(page_seg_df: pd.DataFrame) -> dict:
    """Compute segment-level metrics aggregating all pages for that (ts, seg)."""
    total_items = int(page_seg_df["item_count"].sum())
    total_bytes = int(page_seg_df["total_bytes"].sum())
    total_asfc  = int(page_seg_df["sum_asfc"].sum())

    hot_items = int(page_seg_df["hot_item_count"].sum()) if "hot_item_count" in page_seg_df.columns else 0
    hot_bytes = int(page_seg_df["hot_bytes"].sum()) if "hot_bytes" in page_seg_df.columns else 0

    HIR = (hot_items / total_items) if total_items > 0 else np.nan
    HBR = (hot_bytes / total_bytes) if total_bytes > 0 else np.nan

    hb = page_seg_df["hot_bytes"].fillna(0).to_numpy(dtype=float)
    gini_pages = gini(hb)
    k10 = min(10, len(hb)) if len(hb) > 0 else 0
    top10_share = float(np.sort(hb)[-k10:].sum() / hb.sum()) if hb.sum() > 0 and k10 > 0 else 0.0
    k10pct = max(1, int(math.ceil(0.10 * len(hb)))) if len(hb) > 0 else 0
    top10pct_share = float(np.sort(hb)[-k10pct:].sum() / hb.sum()) if hb.sum() > 0 and k10pct > 0 else 0.0

    hcn80 = coverage_k(hb, 0.8)
    hcn80_frac = (hcn80 / len(hb)) if len(hb) > 0 else 0.0

    ent = entropy(hb)
    ent_norm = (ent / math.log(len(hb))) if len(hb) > 1 else 0.0

    ratios = (page_seg_df["hot_bytes"].fillna(0) / page_seg_df["total_bytes"].replace(0, np.nan)).fillna(0.0)
    mostly_hot = float((ratios >= 0.8).mean())
    mixed = float(((ratios >= 0.2) & (ratios < 0.8)).mean())
    mostly_cold = float((ratios < 0.2).mean())

    return dict(
        total_items=total_items,
        total_bytes=total_bytes,
        total_asfc=total_asfc,
        hot_items=hot_items,
        hot_bytes=hot_bytes,
        HIR_seg=HIR,
        HBR_seg=HBR,
        Gini_page_hotbytes=gini_pages,
        Top10_hotbytes_share=top10_share,
        Top10pct_hotbytes_share=top10pct_share,
        HCN80_pages=hcn80,
        HCN80_pages_frac=hcn80_frac,
        Entropy_hotbytes_norm=ent_norm,
        Pages_mostly_hot_frac=mostly_hot,
        Pages_mixed_frac=mixed,
        Pages_mostly_cold_frac=mostly_cold,
    )


def summarize_top10_pages(page_seg_df: pd.DataFrame) -> dict:
    """For the top-10 pages (by sum_asfc), compute med/IQR of hot ratios."""
    if page_seg_df.empty:
        return dict(
            Top10_hot_item_ratio_median=np.nan,
            Top10_hot_item_ratio_IQR=np.nan,
            Top10_hot_byte_ratio_median=np.nan,
            Top10_hot_byte_ratio_IQR=np.nan,
        )
    top10 = page_seg_df.sort_values("sum_asfc", ascending=False).head(10).copy()
    top10["hot_item_ratio"] = (top10["hot_item_count"] / top10["item_count"].replace(0, np.nan)).fillna(0.0)
    top10["hot_byte_ratio"] = (top10["hot_bytes"] / top10["total_bytes"].replace(0, np.nan)).fillna(0.0)

    def med_iqr(series: pd.Series) -> Tuple[float,float]:
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        return float(series.median()), float(q3 - q1)

    h_item_med, h_item_iqr = med_iqr(top10["hot_item_ratio"])
    h_byte_med, h_byte_iqr = med_iqr(top10["hot_byte_ratio"])

    return dict(
        Top10_hot_item_ratio_median=h_item_med,
        Top10_hot_item_ratio_IQR=h_item_iqr,
        Top10_hot_byte_ratio_median=h_byte_med,
        Top10_hot_byte_ratio_IQR=h_byte_iqr,
    )


# ----------------------- Main pipeline -----------------------

def run_pipeline(seg_csv: Path, page_csv: Path, outdir: Path, S: int = 3, K_ts: int = 7):
    outdir.mkdir(parents=True, exist_ok=True)

    seg = pd.read_csv(seg_csv)
    page = pd.read_csv(page_csv)

    for c in ["ts","seg_id"]:
        if c in seg.columns:
            seg[c] = pd.to_numeric(seg[c], errors="coerce").astype("Int64")
        if c in page.columns:
            page[c] = pd.to_numeric(page[c], errors="coerce").astype("Int64")
    page["page_idx"] = pd.to_numeric(page.get("page_idx", 0), errors="coerce").fillna(0).astype(int)

    all_ts = sorted(pd.unique(seg["ts"].dropna().astype(int)).tolist())
    chosen_ts = pick_even_ts(all_ts, K_ts)

    rows = []

    for ts in chosen_ts:
        seg_ts = seg[seg["ts"] == ts].copy()
        if seg_ts.empty:
            continue

        # pick top S segments by total ASFC from seg CSV
        top_segs = top_segments_by_total_asfc(seg_ts, S)

        for sid in top_segs:
            seg_row = seg_ts[seg_ts["seg_id"] == sid]
            if seg_row.empty:
                continue
            row = seg_row.iloc[0]

            # ---- segment mosaic (bin composition) ----
            fig, ax = plt.subplots(figsize=(5, 3))
            segment_mosaic(ax, row, total_blocks=1000, ncols=50)
            ax.set_title(f"TS {ts} — seg {int(sid)}: bin composition", fontsize=11)
            fig.tight_layout()
            fig.savefig(outdir / f"seg_{ts}_{int(sid)}.png", dpi=150)
            plt.close(fig)

            # ---- page-level metrics + mosaics ----
            page_seg = page[(page["ts"] == ts) & (page["seg_id"] == sid)].copy()
            if page_seg.empty:
                metrics = {k: np.nan for k in [
                    "total_items","total_bytes","total_asfc","hot_items","hot_bytes",
                    "HIR_seg","HBR_seg","Gini_page_hotbytes","Top10_hotbytes_share",
                    "Top10pct_hotbytes_share","HCN80_pages","HCN80_pages_frac",
                    "Entropy_hotbytes_norm","Pages_mostly_hot_frac","Pages_mixed_frac","Pages_mostly_cold_frac"
                ]}
                top10_stats = {k: np.nan for k in [
                    "Top10_hot_item_ratio_median","Top10_hot_item_ratio_IQR",
                    "Top10_hot_byte_ratio_median","Top10_hot_byte_ratio_IQR"
                ]}
            else:
                metrics = compute_segment_metrics_from_pages(page_seg)
                top10_stats = summarize_top10_pages(page_seg)

                # top-10 pages mosaic (by sum_asfc)
                top10 = page_seg.sort_values("sum_asfc", ascending=False).head(10).copy()
                n_pages = len(top10)
                ncols = 5
                nrows = math.ceil(n_pages / ncols) if n_pages > 0 else 1
                fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*2.6, nrows*2.4))
                if nrows == 1 and ncols == 1:
                    axes = np.array([[axes]])
                elif nrows == 1:
                    axes = np.array([axes])
                elif ncols == 1:
                    axes = np.array([[ax] for ax in axes])

                axes_flat = axes.flatten()
                for i in range(n_pages):
                    axp = axes_flat[i]
                    r = top10.iloc[i]
                    page_mosaic(axp, int(r["item_count"]), int(r["hot_item_count"]))
                    axp.set_title(f"p{int(r['page_idx'])}\nitems={int(r['item_count'])}, hot={int(r['hot_item_count'])}", fontsize=9)
                for j in range(n_pages, len(axes_flat)):
                    axes_flat[j].axis('off')

                fig.suptitle(f"TS {ts} — seg {int(sid)}: top-10 pages (hot vs cold items)", fontsize=12)
                fig.tight_layout(rect=[0, 0, 1, 0.95])
                fig.savefig(outdir / f"pages_{ts}_{int(sid)}.png", dpi=150)
                plt.close(fig)

            row_dict = dict(
                ts=int(ts),
                seg_id=int(sid),
                seg_item_count=int(row.get("item_count", np.nan)) if pd.notna(row.get("item_count", np.nan)) else np.nan,
                seg_total_bytes=int(row.get("total_bytes", np.nan)) if pd.notna(row.get("total_bytes", np.nan)) else np.nan,
                seg_sum_asfc=int(row.get("sum_asfc", np.nan)) if pd.notna(row.get("sum_asfc", np.nan)) else np.nan,
            )
            row_dict.update(metrics)
            row_dict.update(top10_stats)
            rows.append(row_dict)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(outdir / "metrics_summary.csv", index=False)

    with open(outdir / "README.txt", "w") as f:
        f.write(
            "Artifacts:\n"
            "- metrics_summary.csv : per-(ts, seg_id) metrics for the chosen epochs and top-3 segments\n"
            "- seg_{ts}_{seg}.png : segment bin-composition mosaic (1000 tiles across ASFC bins)\n"
            "- pages_{ts}_{seg}.png : grid of top-10 pages mosaics (hot vs cold items)\n"
        )

    print(f"Done. Timestamps used: {chosen_ts}")
    print(f"Wrote: {outdir/'metrics_summary.csv'}")
    print(f"PNG examples (per ts & segment): seg_{{ts}}_{{seg}}.png, pages_{{ts}}_{{seg}}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seg", type=Path, default=Path("seg_new.csv"))
    p.add_argument("--page", type=Path, default=Path("page_new.csv"))
    p.add_argument("--outdir", type=Path, default=Path("out"))
    p.add_argument("--topS", type=int, default=3, help="Top S segments by total ASFC (seg CSV)")
    p.add_argument("--kts", type=int, default=7, help="Number of timestamps to sample evenly")
    args = p.parse_args()

    run_pipeline(args.seg, args.page, args.outdir, S=args.topS, K_ts=args.kts)


if __name__ == "__main__":
    main()

