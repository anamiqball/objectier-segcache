#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-segment view for Segcache ASFC (new CSV schema with finer bins).

Controls:
  - Timestamp selector (dropdown with available ts)
  - Metric selector (temperature or total ASFC)
  - Top-N selector (e.g., 10/20/50)

At selected time T, shows:
  1) Top-N bar chart (by chosen metric)
  2) Scatter: seg_age_sec (x) vs temperature (y), bubble size = total_bytes
  3) Coverage curve: cumulative share of chosen metric vs share of segments
  4) Table of top-N segments with key stats
"""

import os
import numpy as np
import pandas as pd

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import Dash, dcc, html, dash_table, Input, Output

# ---------- CONFIG ----------
CSV_PATH = "/Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/seg_12g_asfc_timeseries.csv"
TOPN_CHOICES = [10, 20, 50, 100]
METRIC_CHOICES = {
    "temperature (ASFC/byte)": "temp",
    "total ASFC": "sum_asfc",
}

# Updated bins (no bin16_plus in new CSV)
BINS = ["bin0","bin1","bin2_3","bin4_7","bin8_15","bin16_31","bin32_63","bin64_127"]

# ---------- LOAD ----------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH, comment="#")

needed = [
    "ts","seg_id","item_count","total_bytes","sum_asfc","temp","seg_age_sec",
] + BINS
missing = [c for c in needed if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV: {missing}")

# Normalize types
int_cols = ["ts","seg_id","item_count","total_bytes","sum_asfc","seg_age_sec"] + BINS
for c in int_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
df["temp"] = pd.to_numeric(df["temp"], errors="coerce").fillna(0.0)

# Available timestamps (sorted)
ts_values = sorted(df["ts"].unique().tolist())
default_ts = ts_values[-1] if ts_values else 0

# ---------- HELPERS ----------
def slice_at_ts(frame: pd.DataFrame, ts: int) -> pd.DataFrame:
    return frame[frame["ts"] == int(ts)].copy()

def topn_by_metric(g: pd.DataFrame, metric_col: str, n: int) -> pd.DataFrame:
    if g.empty:
        return g
    return g.sort_values(metric_col, ascending=False).head(n)

def coverage_curve(g: pd.DataFrame, metric_col: str):
    if g.empty:
        return np.array([]), np.array([])
    f = g.sort_values(metric_col, ascending=False).reset_index(drop=True)
    total = f[metric_col].sum()
    x = (np.arange(len(f)) + 1) / max(1, len(f))
    if total <= 0:
        y = np.zeros(len(f))
    else:
        y = f[metric_col].cumsum().values / float(total)
    return x, y

# ---------- FIGURES ----------
def fig_topn_bars(g_top: pd.DataFrame, metric_label: str, metric_col: str) -> go.Figure:
    if g_top.empty:
        return go.Figure()
    disp = g_top.sort_values(metric_col, ascending=True)
    fig = go.Figure(go.Bar(
        x=disp[metric_col],
        y=[str(s) for s in disp["seg_id"]],
        orientation="h",
        hovertemplate="seg=%{y}<br>"+metric_label+"=%{x}<extra></extra>"
    ))
    fig.update_layout(
        title=f"Top {len(g_top)} segments by {metric_label}",
        xaxis_title=metric_label,
        yaxis_title="seg_id",
        margin=dict(l=80, r=40, t=50, b=50),
    )
    return fig

def fig_scatter_age_temp(g: pd.DataFrame) -> go.Figure:
    if g.empty:
        return go.Figure()
    # bubble size √bytes (scaled) with a floor so tiny segments are visible
    max_bytes = max(1, g["total_bytes"].max())
    sizes = 6.0 * np.sqrt(np.clip(g["total_bytes"].values, 0, None) / max_bytes) + 6.0
    fig = go.Figure(go.Scatter(
        x=g["seg_age_sec"], y=g["temp"],
        mode="markers",
        marker=dict(size=sizes),
        text=[f"seg {sid}" for sid in g["seg_id"]],
        hovertemplate="seg=%{text}<br>age=%{x}s<br>temp=%{y:.6f}<br>bytes=%{customdata}<extra></extra>",
        customdata=g["total_bytes"],
    ))
    fig.update_layout(
        title="All segments: age vs temperature (bubble = bytes)",
        xaxis_title="segment age (seconds)",
        yaxis_title="temperature (ASFC/byte)",
        margin=dict(l=70, r=40, t=50, b=60),
    )
    return fig

def fig_coverage(g: pd.DataFrame, metric_label: str, metric_col: str) -> go.Figure:
    x, y = coverage_curve(g, metric_col)
    fig = go.Figure()
    if len(x):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="coverage"))
    fig.update_layout(
        title=f"Coverage curve at selected time — {metric_label}",
        xaxis_title="share of segments (sorted by metric)",
        yaxis_title=f"cumulative share of {metric_label}",
        margin=dict(l=70, r=40, t=50, b=60),
        yaxis=dict(range=[0, 1]),
        xaxis=dict(range=[0, 1]),
        shapes=[dict(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(width=1, dash="dot"))],
    )
    return fig

def make_table(g_top: pd.DataFrame, metric_label: str, metric_col: str) -> dash_table.DataTable:
    if g_top.empty:
        data = []
    else:
        tdf = g_top[["seg_id","temp","sum_asfc","total_bytes","seg_age_sec"]].copy()
        tdf = tdf.rename(columns={
            "seg_id": "seg",
            "temp": "temperature",
            "sum_asfc": "total_asfc",
            "total_bytes": "bytes",
            "seg_age_sec": "age_sec",
        })
        tdf = tdf.sort_values("temperature" if metric_col=="temp" else "total_asfc", ascending=False)
        data = tdf.to_dict("records")

    return dash_table.DataTable(
        columns=[{"name": c, "id": c} for c in ["seg","temperature","total_asfc","bytes","age_sec"]],
        data=data,
        style_table={"overflowX": "auto"},
        style_cell={"padding": "6px", "fontFamily": "Menlo, monospace", "fontSize": 13},
        style_header={"fontWeight": "600"},
        page_size=20,
    )

# ---------- APP ----------
app = Dash(__name__)
app.title = "Segcache ASFC — Cross-segment"

metric_options = [{"label": k, "value": v} for k, v in METRIC_CHOICES.items()]
ts_options = [{"label": str(t), "value": int(t)} for t in ts_values]

app.layout = html.Div(
    style={"fontFamily": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial", "maxWidth": "1200px", "margin": "0 auto"},
    children=[
        html.H2("Segcache ASFC — cross-segment comparison"),
        html.Div([
            html.Label("Timestamp:"),
            dcc.Dropdown(id="ts-dd", options=ts_options, value=default_ts, searchable=True, style={"width": "240px"}),

            html.Label("Metric:", style={"marginLeft": "24px"}),
            dcc.Dropdown(id="metric-dd", options=metric_options, value="temp", clearable=False, style={"width": "260px"}),

            html.Label("Top-N:", style={"marginLeft": "24px"}),
            dcc.Dropdown(id="topn-dd", options=[{"label": n, "value": n} for n in TOPN_CHOICES], value=20, clearable=False, style={"width": "120px"}),
        ],
        style={"display": "flex", "alignItems": "center", "gap": "10px"}),

        html.Br(),
        html.Div([
            dcc.Graph(id="topn-bars", style={"width": "48%"}),
            dcc.Graph(id="scatter-age-temp", style={"width": "48%"}),
        ], style={"display": "flex", "gap": "4%", "flexWrap": "wrap"}),

        dcc.Graph(id="coverage-curve"),
        html.H3("Top-N segments (at selected time)"),
        html.Div(id="topn-table"),

        html.Hr(),
        html.Div([
            html.Div(f"Loaded: {CSV_PATH}", style={"color": "#666"}),
            html.Div(f"Timestamps: {len(ts_values)}", style={"color": "#666"}),
        ]),
    ]
)

# ---------- Callbacks ----------
@app.callback(
    Output("topn-bars", "figure"),
    Output("scatter-age-temp", "figure"),
    Output("coverage-curve", "figure"),
    Output("topn-table", "children"),
    Input("ts-dd", "value"),
    Input("metric-dd", "value"),
    Input("topn-dd", "value"),
)
def update(ts_sel, metric_col, topn):
    metric_label = "temperature (ASFC/byte)" if metric_col == "temp" else "total ASFC"
    g = slice_at_ts(df, ts_sel)

    g_top = topn_by_metric(g, metric_col, int(topn))
    bars  = fig_topn_bars(g_top, metric_label, metric_col)
    scat  = fig_scatter_age_temp(g)
    cov   = fig_coverage(g, metric_label, metric_col)
    table = make_table(g_top, metric_label, metric_col)

    return bars, scat, cov, table

if __name__ == "__main__":
    print("Running on http://127.0.0.1:8051")
    app.run(debug=False, port=8051)

