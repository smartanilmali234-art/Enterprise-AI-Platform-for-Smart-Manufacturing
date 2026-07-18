# AI Quality Inspection — Defect Detection

## Overview

The **Defect Detection** module applies computer-vision and statistical quality analytics to identify product defects early in the production cycle. It tracks defect rates per line, monitors yield trends, and supports quality teams in reducing rework and scrap.

## Capabilities

- Real-time defect-rate tracking across production lines
- Quality yield proxy (first-pass yield) computation
- Defect trend visualization and line-level comparison
- Vision-model confidence reporting
- Integration with the Executive Control Tower

## Data Model

| Field | Description |
|-------|-------------|
| `date` | Inspection date |
| `production_line` | Production line identifier |
| `units_checked` | Total units inspected |
| `defects_found` | Defective units detected |
| `defect_rate_pct` | Defect rate as a percentage |

## Integration

This module feeds quality KPIs into the unified Executive Dashboard (`app.py` at the repository root), where defect status is surfaced alongside reliability and planning signals.

## Roadmap

- Deep-learning vision model for automated visual inspection
- Real-time camera feed integration with edge inference
- Automated rework-loop triggering on threshold breach
