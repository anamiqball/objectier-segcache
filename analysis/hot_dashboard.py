#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ---------- CONFIG (change defaults if needed) ----------
DEFAULT_CSV = "/Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/page_analysis/page_new.csv"
HOT_THRESH_HOT = 0.8
HOT_THRESH_COLD = 0.2

# ---------- METRIC HELPERS ----------
def gini_coefficient(x: np.ndarray) -> float:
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
    return max(0.0, min(1.0, float(g)))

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
    return idx + 1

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
    Hmax = float(math.log(n))
    return float(H / Hmax) if Hmax > 0.0 else 0.0

# ---------- LOAD ----------
@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"ts", "seg_id", "page_idx", "total_bytes", "hot_bytes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    return df

# ---------- UI ----------
st.set_page_config(page_title="Segcache Hotness Dashboard", layout="wide")
st.title("🔥 Segcache Hot Item Distribution — Dashboard")

with st.sidebar:
    st.header("Settings")
    csv_path = st.text_input("CSV path", value=DEFAULT_CSV)
    uploaded = st.file_uploader("...or upload CSV (overrides path)", type=["csv"])
    hot_hi = st.number_input("Mostly hot threshold", value=float(HOT_THRESH_HOT), min_value=0.0, max_value=1.0, step=0.05)
    cold_lo = st.number_input("Mostly cold threshold", value=float(HOT_THRESH_COLD), min_value=0.0, max_value=1.0, step=0.05)
    topN_heatmap = st.slider("Heatmap: show top-N segments by hot_bytes (ts filter)", min_value=5, max_value=200, value=40, step=5)

try:
    df = load_csv(uploaded if uploaded is not None else csv_path)
except Exception as e:
    st.error(f"Failed to load CSV: {e}")
    st.stop()

# computed columns
df = df.copy()
df["hot_frac"] = np.where(df["total_bytes"] > 0, df["hot_bytes"] / df["total_bytes"], 0.0)

# Filters: ts (required), seg_id (optional)
ts_list = sorted(df["ts"].unique().tolist())
col_ts, col_seg = st.columns([1, 1])
with col_ts:
    ts_val = st.selectbox("Select ts", ts_list, index=0)
df_ts = df[df["ts"] == ts_val]

seg_list = sorted(df_ts["seg_id"].unique().tolist())
with col_seg:
    seg_filter_enabled = st.checkbox("Filter by segment?", value=False)
    if seg_filter_enabled:
        seg_val = st.selectbox("Select seg_id", seg_list, index=0)
        seg_df = df_ts[df_ts["seg_id"] == seg_val].copy()
    else:
        seg_val = None
        seg_df = df_ts.copy()

# Guard when no segment/pages
if seg_df.empty:
    st.warning("No rows for the selected filters.")
    st.stop()

# When plotting “per segment” charts, we need a single segment. If multiple, offer a picker.
if not seg_filter_enabled:
    # Pick the segment with the highest total hot bytes as default
    totals = seg_df.groupby("seg_id", as_index=False)["hot_bytes"].sum().sort_values("hot_bytes", ascending=False)
    default_seg = int(totals.iloc[0]["seg_id"])
    st.info(f"No segment selected; showing per-segment charts for seg_id **{default_seg}** (highest hot bytes)")
    seg_val = default_seg

seg_one = seg_df[seg_df["seg_id"] == seg_val].copy()
seg_one = seg_one.sort_values("hot_bytes", ascending=False, ignore_index=True)

# --------- ROW 1: Sorted bar & Pareto/HCN80 ---------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Hot bytes per page (sorted)")
    fig = plt.figure()
    plt.bar(range(len(seg_one)), seg_one["hot_bytes"])
    plt.xlabel("Pages (ranked)")
    plt.ylabel("Hot bytes")
    plt.title(f"ts={ts_val}, seg_id={seg_val}")
    st.pyplot(fig, clear_figure=True)

with c2:
    st.subheader("Cumulative coverage (Pareto) & HCN80")
    hot = seg_one["hot_bytes"].to_numpy()
    tot = hot.sum() if hot.sum() > 0 else 1.0
    cum = np.cumsum(hot) / tot
    hcn80 = int(np.searchsorted(cum, 0.8) + 1)

    fig = plt.figure()
    plt.plot(range(1, len(cum) + 1), cum, marker="o")
    plt.axhline(0.8, linestyle="--")
    plt.axvline(hcn80, linestyle="--")
    plt.xlabel("Top-K pages")
    plt.ylabel("Cumulative share of hot bytes")
    plt.title(f"ts={ts_val}, seg_id={seg_val}, HCN80={hcn80}")
    st.pyplot(fig, clear_figure=True)

# --------- ROW 2: Lorenz & Hot fraction histogram ---------
c3, c4 = st.columns(2)

with c3:
    st.subheader("Lorenz curve (inequality of hotness)")
    x = np.sort(seg_one["hot_bytes"].to_numpy())
    totx = x.sum() if x.sum() > 0 else 1.0
    cum_pop = np.linspace(0, 1, x.size + 1)
    cum_hot = np.concatenate([[0], np.cumsum(x) / totx])
    gini = gini_coefficient(seg_one["hot_bytes"].to_numpy())

    fig = plt.figure()
    plt.plot(cum_pop, cum_hot, marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Cumulative share of pages")
    plt.ylabel("Cumulative share of hot bytes")
    plt.title(f"Lorenz (ts={ts_val}, seg_id={seg_val}) — Gini={gini:.3f}")
    st.pyplot(fig, clear_figure=True)

with c4:
    st.subheader("Per-page hot fraction")
    fig = plt.figure()
    plt.hist(seg_one["hot_frac"], bins=20)
    plt.axvline(cold_lo, linestyle="--")
    plt.axvline(hot_hi, linestyle="--")
    plt.xlabel("hot_bytes / total_bytes")
    plt.ylabel("Number of pages")
    plt.title(f"ts={ts_val}, seg_id={seg_val} (cold≤{cold_lo}, hot≥{hot_hi})")
    st.pyplot(fig, clear_figure=True)

# --------- ROW 3: Page-type composition & Scatter ---------
c5, c6 = st.columns(2)

with c5:
    st.subheader("Page-type composition")
    hot_mask = seg_one["hot_frac"] >= hot_hi
    cold_mask = seg_one["hot_frac"] <= cold_lo
    mixed_mask = (~hot_mask) & (~cold_mask)
    counts = [int(cold_mask.sum()), int(mixed_mask.sum()), int(hot_mask.sum())]
    labels = ["mostly cold", "mixed", "mostly hot"]

    fig = plt.figure()
    # single stacked bar
    bottom = 0
    for val in counts:
        plt.bar([0], [val], bottom=bottom)
        bottom += val
    plt.xticks([0], [f"ts={ts_val}, seg={seg_val}"])
    plt.ylabel("# pages")
    plt.title("Page type composition")
    st.pyplot(fig, clear_figure=True)

with c6:
    st.subheader("Hot vs total bytes (per page)")
    fig = plt.figure()
    plt.scatter(seg_one["total_bytes"], seg_one["hot_bytes"])
    plt.xlabel("total_bytes")
    plt.ylabel("hot_bytes")
    plt.title(f"ts={ts_val}, seg_id={seg_val}")
    st.pyplot(fig, clear_figure=True)

# --------- ROW 4: Top-K share curve & Heatmap across segments ---------
c7, c8 = st.columns(2)

with c7:
    st.subheader("Top-K share curve")
    hot_sorted = np.sort(seg_one["hot_bytes"].to_numpy())[::-1]
    tot = hot_sorted.sum() if hot_sorted.sum() > 0 else 1.0
    shares = np.cumsum(hot_sorted) / tot

    fig = plt.figure()
    plt.plot(range(1, len(shares) + 1), shares)
    # annotate Top-10 and Top-10%
    k10 = min(10, len(shares)) if len(shares) else 1
    k10pct = max(1, int(math.ceil(0.10 * len(shares)))) if len(shares) else 1
    if len(shares) > 0:
        plt.axvline(k10, linestyle="--")
        plt.axvline(k10pct, linestyle=":")
    plt.xlabel("K pages")
    plt.ylabel("Share of hot bytes")
    plt.title(f"ts={ts_val}, seg_id={seg_val}")
    st.pyplot(fig, clear_figure=True)

with c8:
    st.subheader(f"Heatmap across segments (ts={ts_val})")
    ts_slice = df[df["ts"] == ts_val].copy()
    # choose top-N segments by total hot bytes for clarity
    agg = ts_slice.groupby("seg_id", as_index=False)["hot_bytes"].sum().sort_values("hot_bytes", ascending=False)
    keep = set(agg.head(topN_heatmap)["seg_id"].tolist())
    ts_slice = ts_slice[ts_slice["seg_id"].isin(keep)]
    heat = ts_slice.pivot_table(index="seg_id", columns="page_idx", values="hot_bytes", aggfunc="sum", fill_value=0)

    fig = plt.figure()
    plt.imshow(heat.values, aspect="auto")
    plt.colorbar(label="hot_bytes")
    plt.xlabel("page_idx")
    plt.ylabel("seg_id (top by hot_bytes)")
    plt.title(f"Hot bytes heatmap (top {min(topN_heatmap, heat.shape[0])} segs)")
    st.pyplot(fig, clear_figure=True)

# --------- Sidebar: quick metrics for current (ts, seg_id) ---------
with st.sidebar:
    st.header("Current segment summary")
    x = seg_one["hot_bytes"].to_numpy(dtype=float)
    gini = gini_coefficient(x)
    k10 = min(10, len(x)) if len(x) else 1
    k10pct = max(1, int(math.ceil(0.10 * len(x)))) if len(x) else 1
    st.write(f"Pages: **{len(x)}**")
    st.write(f"Gini (hot bytes): **{gini:.3f}**")
    st.write(f"Top-10 share: **{top_k_share(x, k10):.3f}**")
    st.write(f"Top-10% share: **{top_k_share(x, k10pct):.3f}**")
    st.write(f"HCN80 (pages): **{hcn_prefix_count_for_target(x, 0.8)}**")
    st.write(f"Entropy (norm): **{normalized_entropy(x):.3f}**")

