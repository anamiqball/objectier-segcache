#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive dashboard for Segcache ASFC per-segment telemetry.

- Click on the time-series or stacked-bins chart to choose a timestamp
  (bars + table update to that ts). Clear selection resets to latest.
- Works with single or multiple epochs.

Reads:  /Users/anam/Documents/Fall25/objectier/segcache/scripts/seg_asfc_timeseries.csv
Runs:   http://127.0.0.1:8050
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash                           # <-- needed for ctx / callback_context
from dash import Dash, dcc, html, dash_table, Input, Output, State, no_update

# ---------- CONFIG ----------
CSV_PATH = "/Users/anam/Documents/Fall25/objectier/segcache/scripts/seg_asfc_timeseries.csv"
BINS = ["bin0", "bin1", "bin2_3", "bin4_7", "bin8_15", "bin16_plus"]
TS_UNIT = "s"  # "s" = seconds since sampler start; set to "min" to plot minutes

# ---------- LOAD ----------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH, comment="#")

expected = [
    "ts","seg_id","item_count","total_bytes","sum_asfc","sum_asfc_over_bytes",
    "bin0","bin1","bin2_3","bin4_7","bin8_15","bin16_plus"
]
missing = [c for c in expected if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

int_cols = ["ts","seg_id","item_count","total_bytes","sum_asfc"] + BINS
for c in int_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
df["sum_asfc_over_bytes"] = pd.to_numeric(df["sum_asfc_over_bytes"], errors="coerce").fillna(0.0)

if TS_UNIT == "min":
    df["ts_plot"] = df["ts"] / 60.0
    ts_label = "time (min since start)"
    to_real_ts = lambda x: int(round(float(x) * 60.0))
else:
    df["ts_plot"] = df["ts"]
    ts_label = "time (s since start)"
    to_real_ts = lambda x: int(round(float(x)))

seg_ids = sorted(df["seg_id"].unique().tolist())
latest_ts = int(df["ts"].max())
latest = df[df["ts"] == latest_ts]
default_seg = int(latest.sort_values("sum_asfc_over_bytes", ascending=False)["seg_id"].head(1).iloc[0])

# ---------- HELPERS ----------
def ema(series: pd.Series, span: int) -> pd.Series:
    if span <= 1:
        return series
    return series.ewm(span=span, adjust=False).mean()

def nearest_ts_for_segment(seg_df: pd.DataFrame, x_click) -> int:
    """Map clicked x (ts_plot) to nearest real ts present for this segment."""
    if pd.isna(x_click) or seg_df.empty:
        return int(seg_df["ts"].max()) if not seg_df.empty else 0
    try:
        target_ts = to_real_ts(x_click)
    except Exception:
        target_ts = int(seg_df["ts"].max())
    ts_vals = seg_df["ts"].unique()
    return int(ts_vals[np.argmin(np.abs(ts_vals - target_ts))])

def coverage_curve(frame: pd.DataFrame, weight_col: str, by: str):
    f = frame.sort_values(weight_col, ascending=False).reset_index(drop=True)
    if len(f) == 0:
        return np.array([]), np.array([])
    if by == "segments":
        x = (np.arange(len(f)) + 1) / len(f)
    elif by == "bytes":
        total_bytes = max(1, f["total_bytes"].sum())
        x = f["total_bytes"].cumsum() / total_bytes
    else:
        raise ValueError("by must be 'segments' or 'bytes'")
    total_w = max(1, f[weight_col].sum())
    y = f[weight_col].cumsum() / total_w
    return x, y

def make_timeseries_fig(g: pd.DataFrame, smooth_span: int, selected_ts: Optional[int]) -> go.Figure:
    g = g.sort_values("ts")
    x = g["ts_plot"]
    t = ema(g["sum_asfc_over_bytes"], smooth_span)
    a = ema(g["sum_asfc"], smooth_span)
    b = ema(g["total_bytes"], smooth_span)
    n = ema(g["item_count"], smooth_span)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=a, mode="lines", name="sum_asfc"), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=t, mode="lines", name="temperature (ASFC per byte)"),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=x, y=b, mode="lines", name="total_bytes"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=n, mode="lines", name="item_count"),
                  secondary_y=False)

    if selected_ts is not None and len(g):
        x_sel = selected_ts/60.0 if TS_UNIT == "min" else selected_ts
        fig.add_vline(x=x_sel, line_width=1.5, line_dash="dash", line_color="gray")

    fig.update_layout(
        title=f"Segment {int(g['seg_id'].iloc[0])} — time series",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=60, r=40, t=50, b=60),
        clickmode="event+select",
    )
    fig.update_xaxes(title_text=ts_label)
    fig.update_yaxes(title_text="sum_asfc / bytes / items", secondary_y=False)
    fig.update_yaxes(title_text="temperature", secondary_y=True)
    return fig

def make_bins_stack_fig(g: pd.DataFrame, smooth_span: int) -> go.Figure:
    g = g.sort_values("ts")
    x = g["ts_plot"]
    denom = g[BINS].sum(axis=1).replace(0, np.nan)
    shares = g[BINS].div(denom, axis=0).fillna(0.0)
    if smooth_span and smooth_span > 1:
        shares = shares.apply(lambda s: ema(s, smooth_span))

    fig = go.Figure()
    for b in BINS:
        fig.add_trace(go.Scatter(x=x, y=shares[b], mode="lines", name=b, stackgroup="one"))
    fig.update_layout(
        title=f"Segment {int(g['seg_id'].iloc[0])} — bin shares over time",
        yaxis=dict(title="share", range=[0, 1]),
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=60, r=40, t=50, b=60),
        clickmode="event+select",
    )
    fig.update_xaxes(title_text=ts_label)
    return fig

def make_bins_bar_at_ts(g: pd.DataFrame, ts_sel: int) -> go.Figure:
    row = g[g["ts"] == ts_sel]
    if row.empty:
        row = g.loc[g["ts"].idxmax()]
    else:
        row = row.iloc[0]
    vals = [int(row[b]) for b in BINS]
    fig = go.Figure(go.Bar(x=BINS, y=vals))
    fig.update_layout(
        title=f"Segment {int(row['seg_id'])} — bin counts @ ts={int(row['ts'])}",
        xaxis_title="bin",
        yaxis_title="count",
        margin=dict(l=60, r=40, t=50, b=60),
    )
    return fig

def latest_stats_table_at_ts(g: pd.DataFrame, ts_sel: int) -> dash_table.DataTable:
    row = g[g["ts"] == ts_sel]
    if row.empty:
        row = g.loc[g["ts"].idxmax()]
    else:
        row = row.iloc[0]
    dft = pd.DataFrame({
        "metric": [
            "ts",
            "item_count",
            "total_bytes",
            "sum_asfc",
            "temperature (ASFC/byte)",
            "bin0","bin1","bin2_3","bin4_7","bin8_15","bin16_plus",
        ],
        "value": [
            int(row["ts"]),
            int(row["item_count"]),
            int(row["total_bytes"]),
            int(row["sum_asfc"]),
            float(row["sum_asfc_over_bytes"]),
            int(row["bin0"]), int(row["bin1"]), int(row["bin2_3"]),
            int(row["bin4_7"]), int(row["bin8_15"]), int(row["bin16_plus"]),
        ]
    })
    return dash_table.DataTable(
        columns=[{"name": c, "id": c} for c in dft.columns],
        data=dft.to_dict("records"),
        style_table={"maxWidth": 520},
        style_cell={"padding": "6px", "fontFamily": "Menlo, monospace", "fontSize": 13},
        style_header={"fontWeight": "600"},
    )

# ---------- APP ----------
app = Dash(__name__)
app.title = "Segcache ASFC Dashboard"

app.layout = html.Div(
    style={"fontFamily": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial"},
    children=[
        html.H2("Segcache ASFC per-segment dashboard"),
        html.Div([
            html.Label("Segment:"),
            dcc.Dropdown(
                id="seg-dd",
                options=[{"label": str(s), "value": int(s)} for s in seg_ids],
                value=default_seg,
                searchable=True,
                style={"width": "320px"}
            ),
            html.Label("Smoothing (EMA span):", style={"marginLeft": "24px"}),
            dcc.Dropdown(
                id="smooth-dd",
                options=[{"label": x, "value": x} for x in [1, 3, 5, 10, 20]],
                value=5, clearable=False,
                style={"width": "120px", "display": "inline-block", "marginLeft": "8px"}
            ),
            html.Button("Clear selection", id="clear-ts", n_clicks=0,
                        style={"marginLeft":"16px","height":"36px"})
        ], style={"display": "flex", "alignItems": "center", "gap": "8px"}),

        dcc.Store(id="selected-ts", data=None),

        html.Br(),
        dcc.Graph(id="ts-fig"),
        dcc.Graph(id="stack-fig"),
        html.Div(id="stats-table"),
        dcc.Graph(id="bars-fig"),

        html.Hr(),
        html.Div([
            html.Div(f"Loaded: {CSV_PATH}", style={"color": "#666"}),
            html.Div(f"Segments: {len(seg_ids)}   |   Latest ts: {int(latest_ts)}", style={"color": "#666"}),
        ]),
    ]
)

# --- Callback A: update the selected ts store from clicks / clears / seg changes ---
@app.callback(
    Output("selected-ts", "data"),
    Input("ts-fig", "clickData"),
    Input("stack-fig", "clickData"),
    Input("clear-ts", "n_clicks"),
    Input("seg-dd", "value"),
    State("selected-ts", "data"),
    prevent_initial_call=False,
)
def pick_ts(ts_click_tsfig, ts_click_stack, n_clear, seg_id, current_sel):
    # figure out what triggered (Dash 2.11+ has dash.ctx; older uses callback_context)
    try:
        trig_id = dash.ctx.triggered_id
    except Exception:
        trig_id = (dash.callback_context.triggered[0]["prop_id"].split(".")[0]
                   if dash.callback_context.triggered else None)

    if trig_id in ("clear-ts", "seg-dd"):
        return None

    # Extract x from whichever graph was clicked
    click = ts_click_tsfig if ts_click_tsfig else ts_click_stack
    if not click:
        return current_sel  # unchanged

    x_val = click["points"][0]["x"]
    g = df[df["seg_id"] == int(seg_id)]
    if g.empty:
        return None
    return nearest_ts_for_segment(g, x_val)

# --- Callback B: rebuild figures/tables whenever seg/smoothing/selection changes ---
@app.callback(
    Output("ts-fig", "figure"),
    Output("stack-fig", "figure"),
    Output("stats-table", "children"),
    Output("bars-fig", "figure"),
    Input("seg-dd", "value"),
    Input("smooth-dd", "value"),
    Input("selected-ts", "data"),
)
def update(seg_id, smooth_span, sel_ts):
    g = df[df["seg_id"] == int(seg_id)].copy()
    if g.empty:
        return go.Figure(), go.Figure(), html.Div("No data."), go.Figure()

    if sel_ts is None:
        sel_ts = int(g["ts"].max())

    ts_fig   = make_timeseries_fig(g, int(smooth_span), sel_ts)
    stackfig = make_bins_stack_fig(g, int(smooth_span))
    table    = latest_stats_table_at_ts(g, sel_ts)
    bars     = make_bins_bar_at_ts(g, sel_ts)
    return ts_fig, stackfig, table, bars

if __name__ == "__main__":
    print("Running on http://127.0.0.1:8050")
    app.run(debug=False)

