#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Segcache ASFC — simple per-segment dashboard (time axis in HOURS)

Graphs (respecting selected time range):
  1) Temperature (ASFC/byte) + Total ASFC over time (dual axis)
  2) Bin shares over time
  3) Total size (bytes) over time
  4) Segment age (seconds) over time
  Panel: Quick stats @ selected time + bin counts @ that time

CSV: edit CSV_PATH below if needed.
URL: http://127.0.0.1:8050  (change port at bottom if you want multiple apps)
"""

import os
import numpy as np
import pandas as pd
from typing import Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import Dash, dcc, html, dash_table, Input, Output, State, no_update

# ---------- CONFIG ----------
CSV_PATH = "/Users/anam/Documents/Fall25/objectier/segcache/analysis/asfc/asfc_analysis/seg_12g_asfc_timeseries.csv"
TS_UNIT = "h"        # time axis for plots; hours in this script
DEFAULT_SMOOTH = 5   # EMA span (set to 1 for no smoothing)

# ---------- LOAD ----------
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH, comment="#")

base_needed = ["ts","seg_id","item_count","total_bytes","sum_asfc","temp","seg_age_sec"]
missing_base = [c for c in base_needed if c not in df.columns]
if missing_base:
    raise ValueError(f"Missing columns in CSV: {missing_base}")

# Detect bins (old vs new schema)
NEW_BINS = ["bin0","bin1","bin2_3","bin4_7","bin8_15",
            "bin16_31","bin32_63","bin64_127","bin128_255"]
OLD_BINS = ["bin0","bin1","bin2_3","bin4_7","bin8_15","bin16_plus"]

if all(c in df.columns for c in NEW_BINS):
    BINS = NEW_BINS
elif all(c in df.columns for c in OLD_BINS):
    BINS = OLD_BINS
else:
    raise ValueError("Could not detect bin columns (neither old nor new set present).")

# Normalize dtypes
int_cols = ["ts","seg_id","item_count","total_bytes","sum_asfc","seg_age_sec"] + BINS
for c in int_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
df["temp"] = pd.to_numeric(df["temp"], errors="coerce").fillna(0.0)

# Time axis → HOURS for plotting; keep raw seconds for RangeSlider logic
if TS_UNIT == "h":
    df["ts_plot"] = df["ts"] / 3600.0
    ts_label = "time (h since start)"
    to_real_ts = lambda x: int(round(float(x) * 3600.0))
elif TS_UNIT == "min":
    df["ts_plot"] = df["ts"] / 60.0
    ts_label = "time (min since start)"
    to_real_ts = lambda x: int(round(float(x) * 60.0))
else:
    df["ts_plot"] = df["ts"]
    ts_label = "time (s since start)"
    to_real_ts = lambda x: int(round(float(x)))

# Defaults
seg_ids = sorted(df["seg_id"].unique().tolist())
latest_ts = int(df["ts"].max())
latest = df[df["ts"] == latest_ts]
default_seg = int(latest.sort_values("temp", ascending=False)["seg_id"].head(1).iloc[0]) if not latest.empty else int(seg_ids[0])

# Range slider domain (raw seconds)
ts_min = int(df["ts"].min())
ts_max = int(df["ts"].max())

def _make_marks_hours(tmin_s: int, tmax_s: int, step_h: int = 1):
    """Marks at whole-hour boundaries."""
    start_h = tmin_s // 3600
    end_h   = tmax_s // 3600
    marks = {}
    for h in range(start_h, end_h + 1, step_h):
        marks[h * 3600] = f"{h}h"
    if (tmax_s // 3600) * 3600 not in marks:
        marks[(tmax_s // 3600) * 3600] = f"{tmax_s // 3600}h"
    return marks

# ---------- HELPERS ----------
def ema(series: pd.Series, span: int) -> pd.Series:
    if span is None or span <= 1:
        return series
    return series.ewm(span=int(span), adjust=False).mean()

def nearest_ts_for_segment(seg_df: pd.DataFrame, x_click) -> int:
    """Map clicked x (ts_plot) to nearest real ts present for this segment (within current range)."""
    if pd.isna(x_click) or seg_df.empty:
        return int(seg_df["ts"].max()) if not seg_df.empty else 0
    try:
        target_ts = to_real_ts(x_click)
    except Exception:
        target_ts = int(seg_df["ts"].max())
    ts_vals = seg_df["ts"].values
    return int(ts_vals[np.argmin(np.abs(ts_vals - target_ts))])

def apply_time_range(g: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    return g[(g["ts"] >= int(lo)) & (g["ts"] <= int(hi))].copy()

# ----- FIGURES -----
def fig_temp_and_asfc(g: pd.DataFrame, smooth_span: int, selected_ts: Optional[int]) -> go.Figure:
    g = g.sort_values("ts")
    x = g["ts_plot"]
    y_temp = ema(g["temp"], smooth_span)
    y_asfc = ema(g["sum_asfc"], smooth_span)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=y_temp, mode="lines", name="temperature (ASFC/byte)"),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=x, y=y_asfc, mode="lines", name="total ASFC"),
                  secondary_y=False)

    if selected_ts is not None and len(g):
        x_sel = selected_ts / 3600.0  # selected_ts in seconds; plot in hours
        fig.add_vline(x=x_sel, line_width=1.5, line_dash="dash", line_color="gray")

    fig.update_layout(
        title=f"Segment {int(g['seg_id'].iloc[0])} — temp & total ASFC over time",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=60, r=40, t=50, b=60),
        clickmode="event+select",
    )
    fig.update_xaxes(title_text=ts_label, tickformat=".1f")
    fig.update_yaxes(title_text="total ASFC", secondary_y=False)
    fig.update_yaxes(title_text="temperature (ASFC/byte)", secondary_y=True)
    return fig

def fig_bins_shares(g: pd.DataFrame, smooth_span: int) -> go.Figure:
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
    fig.update_xaxes(title_text=ts_label, tickformat=".1f")
    return fig

def fig_total_bytes(g: pd.DataFrame, smooth_span: int, selected_ts: Optional[int]) -> go.Figure:
    g = g.sort_values("ts")
    x = g["ts_plot"]
    y = ema(g["total_bytes"], smooth_span)
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", name="total_bytes"))
    if selected_ts is not None and len(g):
        x_sel = selected_ts / 3600.0
        fig.add_vline(x=x_sel, line_width=1.5, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"Segment {int(g['seg_id'].iloc[0])} — total size (bytes) over time",
        xaxis_title=ts_label, yaxis_title="bytes",
        margin=dict(l=60, r=40, t=50, b=60), clickmode="event+select",
    )
    fig.update_xaxes(tickformat=".1f")
    return fig

def fig_seg_age(g: pd.DataFrame, smooth_span: int, selected_ts: Optional[int]) -> go.Figure:
    g = g.sort_values("ts")
    x = g["ts_plot"]
    y = ema(g["seg_age_sec"], smooth_span)
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", name="seg_age_sec"))
    if selected_ts is not None and len(g):
        x_sel = selected_ts / 3600.0
        fig.add_vline(x=x_sel, line_width=1.5, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"Segment {int(g['seg_id'].iloc[0])} — age (seconds) over time",
        xaxis_title=ts_label, yaxis_title="age (sec)",
        margin=dict(l=60, r=40, t=50, b=60), clickmode="event+select",
    )
    fig.update_xaxes(tickformat=".1f")
    return fig

def fig_bins_bar_at_ts(g: pd.DataFrame, ts_sel: int) -> go.Figure:
    row = g[g["ts"] == ts_sel]
    if row.empty:
        row = g.loc[g["ts"].idxmax()]
    else:
        row = row.iloc[0]
    vals = [int(row[b]) for b in BINS]
    fig = go.Figure(go.Bar(x=BINS, y=vals))
    fig.update_layout(
        title=f"Segment {int(row['seg_id'])} — bin counts @ ts={int(row['ts'])}",
        xaxis_title="bin", yaxis_title="count",
        margin=dict(l=60, r=40, t=50, b=60),
    )
    return fig

def table_at_ts(g: pd.DataFrame, ts_sel: int) -> dash_table.DataTable:
    row = g[g["ts"] == ts_sel]
    if row.empty:
        row = g.loc[g["ts"].idxmax()]
    else:
        row = row.iloc[0]
    dft = pd.DataFrame({
        "metric": [
            "ts (s since start)",
            "seg_age_sec",
            "total_bytes",
            "item_count",
            "sum_asfc",
            "temperature (ASFC/byte)",
        ],
        "value": [
            int(row["ts"]),
            int(row["seg_age_sec"]),
            int(row["total_bytes"]),
            int(row["item_count"]),
            int(row["sum_asfc"]),
            float(row["temp"]),
        ]
    })
    return dash_table.DataTable(
        columns=[{"name": c, "id": c} for c in dft.columns],
        data=dft.to_dict("records"),
        style_table={"maxWidth": 560},
        style_cell={"padding": "6px", "fontFamily": "Menlo, monospace", "fontSize": 13},
        style_header={"fontWeight": "600"},
    )

# ---------- APP ----------
app = Dash(__name__)
app.title = "Segcache ASFC — Simple (hours + time range)"
seg_options = [{"label": str(s), "value": int(s)} for s in seg_ids]

app.layout = html.Div(
    style={"fontFamily": "Inter, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial"},
    children=[
        html.H2("Segcache ASFC — simple per-segment view (hours)"),
        html.Div([
            html.Label("Segment:"),
            dcc.Dropdown(id="seg-dd", options=seg_options, value=default_seg,
                         searchable=True, style={"width": "320px"}),

            html.Label("Smoothing (EMA):", style={"marginLeft": "24px"}),
            dcc.Dropdown(
                id="smooth-dd",
                options=[{"label": x, "value": x} for x in [1, 3, 5, 10, 20]],
                value=DEFAULT_SMOOTH, clearable=False,
                style={"width": "120px", "display": "inline-block", "marginLeft": "8px"}
            ),
            html.Button("Clear selection", id="clear-ts", n_clicks=0,
                        style={"marginLeft":"16px","height":"36px"})
        ], style={"display": "flex", "alignItems": "center", "gap": "8px"}),

        html.Div([
            html.Label("Time range (hours):"),
            dcc.RangeSlider(
                id="ts-range",
                min=ts_min, max=ts_max,
                value=[ts_min, ts_max],
                allowCross=False,
                marks=_make_marks_hours(ts_min, ts_max, step_h=1),
                step=None,  # snap to whole-hour marks
                tooltip={"always_visible": False, "placement": "bottom"},
            )
        ], style={"marginTop":"8px"}),

        dcc.Store(id="selected-ts", data=None),

        html.Br(),
        dcc.Graph(id="temp-asfc-fig"),
        dcc.Graph(id="shares-fig"),
        dcc.Graph(id="size-fig"),
        dcc.Graph(id="age-fig"),
        html.Div(id="stats-table"),
        dcc.Graph(id="bins-fig"),

        html.Hr(),
        html.Div([
            html.Div(f"Loaded: {CSV_PATH}", style={"color": "#666"}),
            html.Div(f"Segments: {len(seg_ids)}   |   Latest ts: {int(latest_ts)}", style={"color": "#666"}),
        ]),
    ]
)

# --- Callback A: set/clear selected timestamp (within range) ---
@app.callback(
    Output("selected-ts", "data"),
    Input("temp-asfc-fig", "clickData"),
    Input("shares-fig", "clickData"),
    Input("size-fig", "clickData"),
    Input("age-fig", "clickData"),
    Input("clear-ts", "n_clicks"),
    Input("seg-dd", "value"),
    Input("ts-range", "value"),
    State("selected-ts", "data"),
    prevent_initial_call=False,
)
def pick_ts(cd1, cd2, cd3, cd4, n_clear, seg_id, ts_range, current_sel):
    try:
        trig_id = dash.ctx.triggered_id
    except Exception:
        trig_id = (dash.callback_context.triggered[0]["prop_id"].split(".")[0]
                   if dash.callback_context.triggered else None)

    lo, hi = ts_range if ts_range else (ts_min, ts_max)

    if trig_id in ("clear-ts", "seg-dd", "ts-range"):
        return None

    click = cd1 or cd2 or cd3 or cd4
    if not click:
        return current_sel

    x_val = click["points"][0]["x"]
    g_all = df[df["seg_id"] == int(seg_id)]
    g = apply_time_range(g_all, lo, hi)
    if g.empty:
        return None
    return nearest_ts_for_segment(g, x_val)

# --- Callback B: draw figures + table (respecting time range) ---
@app.callback(
    Output("temp-asfc-fig", "figure"),
    Output("shares-fig", "figure"),
    Output("size-fig", "figure"),
    Output("age-fig", "figure"),
    Output("stats-table", "children"),
    Output("bins-fig", "figure"),
    Input("seg-dd", "value"),
    Input("smooth-dd", "value"),
    Input("selected-ts", "data"),
    Input("ts-range", "value"),
)
def update(seg_id, smooth_span, sel_ts, ts_range):
    lo, hi = ts_range if ts_range else (ts_min, ts_max)
    g_all = df[df["seg_id"] == int(seg_id)].copy()
    g = apply_time_range(g_all, lo, hi)
    if g.empty:
        empty = go.Figure()
        msg = html.Div(f"No data in range for seg {seg_id} ({lo}–{hi} s).")
        return empty, empty, empty, empty, msg, empty

    if sel_ts is None or not (lo <= int(sel_ts) <= hi):
        sel_ts = int(g["ts"].max())

    temp_asfc = fig_temp_and_asfc(g, int(smooth_span), sel_ts)
    sharesfig = fig_bins_shares(g, int(smooth_span))
    sizefig   = fig_total_bytes(g, int(smooth_span), sel_ts)
    agefig    = fig_seg_age(g, int(smooth_span), sel_ts)
    table     = table_at_ts(g, sel_ts)
    bins_bar  = fig_bins_bar_at_ts(g, sel_ts)
    return temp_asfc, sharesfig, sizefig, agefig, table, bins_bar

if __name__ == "__main__":
    print("Running on http://127.0.0.1:8050")
    # Change port if you want multiple dashboards at once, e.g., port=8052
    app.run(debug=False, port=8050)

