# Segcache Analysis — ObjecTier / Systems and Storage Group

Research work on memory-tiering and hot-object consolidation in [Segcache](https://github.com/Thesys-lab/Segcache), conducted at the University of Utah Systems and Storage Group (Prof. Ryan Stutsman).

## Overview

Segcache is a segment-structured cache that groups objects by TTL for efficient expiration. This work extends Segcache with instrumentation for measuring object hotness at both segment and page granularity, with the goal of informing DRAM/SSD tiering decisions.

## Repository Structure

```
segcache/     # Modified Segcache C source
analysis/     # Python analysis and visualization scripts
```

## Segcache Modifications (`segcache/`)

Extensions to the Segcache background thread and core data structures:

- Added epoch-scoped hit counters to estimate recency-weighted hotness per object
- Aggregated hotness at segment level and 4 KiB page level (ASFC — Aggregate Segment/Page Frequency Counter)
- Extended the background scan interface to emit per-segment and per-page hotness summaries without disrupting TTL expiration behavior
- Tracked object churn and coverage across epochs to characterize access skew over time

Key modified files: `background.c`, `seg.c`, `hashtable.c`, `item.h`

## Analysis Scripts (`analysis/`)

Python scripts for processing and visualizing Segcache trace output:

| Script | Description |
|---|---|
| `seg_asfc_dash.py` | Interactive dashboard for segment-level ASFC timeseries |
| `seg_age_asfc_dash.py` | Segment age vs. hotness cross-analysis |
| `seg_asfc_cross.py` | Cross-epoch hotness correlation |
| `page_analysis.py` | Page-level hotness analysis |
| `page_analysis_metrics.py` | CDF and distributional summaries of page hotness |
| `seg_pages_metrics.py` | Segment/page coverage and skew metrics |
| `hot_dashboard.py` | Hot-object identification and tracking |
| `churn.py` | Object churn rate across epochs |
| `plots.py` | Summary plots for skew, miss rate, and throughput |

## Language

C (Segcache core), Python 3 (analysis)
