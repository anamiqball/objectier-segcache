# seg_page_skew_report.py
import os, math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SEG_CSV  = "seg_new.csv"
PAGE_CSV = "page_new.csv"

def gini(x):
    x = np.asarray(x, dtype=float)
    x = x[x >= 0]
    if x.size == 0: return float("nan")
    if np.allclose(x, 0): return 0.0
    xs = np.sort(x)
    n  = xs.size
    cum = np.cumsum(xs)
    # Gini via Lorenz curve area:
    return 1 - 2 * np.trapz(cum / cum[-1], dx=1.0 / n)

def coverage_xy(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0: return np.array([]), np.array([])
    order = np.argsort(v)[::-1]
    v = v[order]
    tot = v.sum()
    x = (np.arange(1, len(v)+1) / len(v))
    y = np.zeros_like(x) if tot <= 0 else np.cumsum(v) / tot
    return x, y

def top_share(values, frac=0.10):
    v = np.asarray(values, dtype=float)
    if v.size == 0: return float("nan")
    k = max(1, int(math.ceil(frac * len(v))))
    v = np.sort(v)[::-1]
    tot = v.sum()
    return float(v[:k].sum() / tot) if tot > 0 else float("nan")

# ---- Load
seg  = pd.read_csv(SEG_CSV)
page = pd.read_csv(PAGE_CSV)

for c in seg.columns:
    if c in ["ts","seg_id","item_count","total_bytes","sum_asfc"]:
        seg[c] = pd.to_numeric(seg[c], errors="coerce")
seg["temp"] = pd.to_numeric(seg.get("temp", 0.0), errors="coerce")
seg = seg.dropna(subset=["ts","seg_id","sum_asfc","total_bytes","item_count"]).copy()
for c in ["ts","seg_id","item_count","total_bytes","sum_asfc"]:
    seg[c] = seg[c].astype(int)

for c in page.columns:
    if c in ["ts","seg_id","page_idx","page_start_off","item_count","total_bytes","sum_asfc"]:
        page[c] = pd.to_numeric(page[c], errors="coerce")
page = page.dropna(subset=["ts","seg_id","page_idx","sum_asfc","total_bytes","item_count"]).copy()
for c in ["ts","seg_id","page_idx","page_start_off","item_count","total_bytes","sum_asfc"]:
    if c in page.columns:
        page[c] = page[c].astype(int)

# ---- Choose ref epoch = latest overlapping ts
common_ts = sorted(set(seg["ts"]).intersection(set(page["ts"])))
ref_ts = int(common_ts[-1]) if common_ts else int(seg["ts"].max())
seg_t  = seg[seg["ts"] == ref_ts].copy()
page_t = page[page["ts"] == ref_ts].copy()

# ---- 1) Segment-level coverage (by total ASFC)
x_seg, y_seg = coverage_xy(seg_t["sum_asfc"].values)
plt.figure(figsize=(7.2, 4.2))
if x_seg.size: plt.plot(x_seg, y_seg)
plt.plot([0,1],[0,1], linestyle="--")
plt.title(f"Segment-level coverage (ts={ref_ts})")
plt.xlabel("Share of segments (sorted by total ASFC)")
plt.ylabel("Cumulative share of total ASFC")
plt.tight_layout()
plt.savefig("seg_coverage.png", dpi=160)
plt.close()

# ---- 2) Top-20 segments by total ASFC
topN    = 20
top_seg = seg_t.sort_values("sum_asfc", ascending=False).head(topN)
plt.figure(figsize=(7.2, 5.6))
plt.barh([str(s) for s in top_seg["seg_id"].values[::-1]], top_seg["sum_asfc"].values[::-1])
plt.title(f"Top {topN} segments by total ASFC (ts={ref_ts})")
plt.xlabel("total ASFC")
plt.ylabel("seg_id")
plt.tight_layout()
plt.savefig("top_segments.png", dpi=160)
plt.close()

# ---- 3) Page-level coverage for the top-3 segs (by total ASFC)
top3 = seg_t.sort_values("sum_asfc", ascending=False).head(3)["seg_id"].tolist()
rows = []
for sid in top3:
    p = page_t[page_t["seg_id"] == sid]
    x, y = coverage_xy(p["sum_asfc"].values)
    g    = gini(p["sum_asfc"].values) if len(p) > 0 else float("nan")
    s10  = top_share(p["sum_asfc"].values, 0.10)

    plt.figure(figsize=(7.2, 4.2))
    if x.size: plt.plot(x, y)
    plt.plot([0,1],[0,1], linestyle="--")
    plt.title(f"Page-level coverage in seg {sid} (ts={ref_ts})")
    plt.xlabel("Share of pages (sorted by page ASFC)")
    plt.ylabel("Cumulative share of seg ASFC")
    plt.tight_layout()
    plt.savefig(f"page_cov_seg{sid}.png", dpi=160)
    plt.close()

    rows.append({
        "ts": ref_ts,
        "level": f"pages_in_seg_{sid}",
        "count": int(len(p)),
        "gini_ASFC": round(g, 4) if not math.isnan(g) else None,
        "top10pct_share_ASFC": round(s10, 4) if s10 == s10 else None,  # NaN-safe
        "total_ASFC": int(p["sum_asfc"].sum() if len(p) else 0)
    })

# ---- 4) Segment-level skew metrics
g_seg   = gini(seg_t["sum_asfc"].values) if len(seg_t) > 0 else float("nan")
s10_seg = top_share(seg_t["sum_asfc"].values, 0.10)
summary = pd.DataFrame([{
    "ts": ref_ts,
    "level": "segments",
    "count": int(len(seg_t)),
    "gini_ASFC": round(g_seg, 4) if not math.isnan(g_seg) else None,
    "top10pct_share_ASFC": round(s10_seg, 4) if s10_seg == s10_seg else None,
    "total_ASFC": int(seg_t["sum_asfc"].sum())
}] + rows)

summary.to_csv("skew_summary.csv", index=False)
top_seg[["seg_id","sum_asfc","temp","total_bytes","item_count"]].to_csv("top20_segments.csv", index=False)

print("Reference epoch (ts):", ref_ts)
print("Saved:")
print("seg_coverage.png")
print("top_segments.png")
for sid in top3:
    print(f"page_cov_seg{sid}.png")
print("Tables:")
print("skew_summary.csv")
print("top20_segments.csv")

