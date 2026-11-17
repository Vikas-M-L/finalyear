"""
Interactive Plotly data visualizations for the Image Hallucination & Prompt Adherence Dashboard.
"""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Common dark theme styling
PLOTLY_THEME = "plotly_dark"
COLOR_PRIMARY = "#6C63FF"
COLOR_ACCENT = "#06B6D4"
COLOR_SUCCESS = "#10B981"
COLOR_WARNING = "#F59E0B"
COLOR_DANGER = "#EF4444"
BG_TRANSPARENT = "rgba(0,0,0,0)"
PAPER_BG = "rgba(20, 24, 39, 0.7)"


def create_gauge_chart(score: float, title: str = "Composite Quality") -> go.Figure:
    """Creates a sleek, futuristic semi-circular gauge chart for a 0-100 score."""
    score = float(max(0.0, min(100.0, score)))

    if score >= 75:
        bar_color = COLOR_SUCCESS
    elif score >= 50:
        bar_color = COLOR_WARNING
    else:
        bar_color = COLOR_DANGER

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": f"<b>{title}</b>", "font": {"size": 18, "color": "#F3F4F6"}},
            number={"suffix": " / 100", "font": {"size": 32, "color": "#FFFFFF", "family": "Inter, sans-serif"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#6B7280"},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": "rgba(255, 255, 255, 0.05)",
                "borderwidth": 1,
                "bordercolor": "rgba(255, 255, 255, 0.1)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.15)"},
                    {"range": [50, 75], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [75, 100], "color": "rgba(16, 185, 129, 0.15)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 3},
                    "thickness": 0.8,
                    "value": score,
                },
            },
        )
    )

    fig.update_layout(
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        margin=dict(l=25, r=25, t=50, b=25),
        height=260,
        font=dict(color="#E5E7EB", family="Inter, sans-serif"),
    )
    return fig


def create_radar_chart(sample: Dict[str, Any]) -> go.Figure:
    """Creates a multi-axis spider/radar chart profiling a single image's evaluation signals."""
    adh = float(sample.get("adherence_score", 0))
    hall = float(sample.get("hallucination_score", 0))
    real = float(sample.get("realism_score", 0))
    clip_val = float(sample.get("clip_score", 0)) * 100.0
    anatomy_val = 100.0 - (float(sample.get("anatomy_anomaly_score", 0.0)) * 100.0)

    categories = [
        "Prompt Adherence",
        "Hallucination Freedom",
        "Visual Realism",
        "CLIP Grounding",
        "Anatomy Integrity",
    ]
    values = [adh, hall, real, clip_val, anatomy_val]
    # Close polygon
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(108, 99, 255, 0.35)",
            line=dict(color="#818CF8", width=2.5),
            marker=dict(size=7, color="#A5B4FC"),
            name="Sample Metrics",
        )
    )

    # Reference benchmark polygon at 70 (Clean quality threshold)
    fig.add_trace(
        go.Scatterpolar(
            r=[70] * len(categories_closed),
            theta=categories_closed,
            line=dict(color="rgba(16, 185, 129, 0.5)", width=1.5, dash="dash"),
            name="Clean Target (70+)",
            showlegend=True,
        )
    )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10, color="#9CA3AF"),
                gridcolor="rgba(255, 255, 255, 0.1)",
                linecolor="rgba(255, 255, 255, 0.1)",
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color="#E5E7EB", family="Inter, sans-serif"),
                gridcolor="rgba(255, 255, 255, 0.1)",
                linecolor="rgba(255, 255, 255, 0.1)",
            ),
            bgcolor="rgba(15, 23, 42, 0.6)",
        ),
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        margin=dict(l=40, r=40, t=30, b=30),
        height=320,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.25,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#9CA3AF"),
        ),
    )
    return fig


def create_score_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Creates a multi-metric distribution chart showing score densities."""
    cols = ["adherence_score", "hallucination_score", "realism_score", "final_score"]
    labels = {
        "adherence_score": "Adherence",
        "hallucination_score": "Hallucination Freedom",
        "realism_score": "Realism",
        "final_score": "Composite Quality",
    }
    colors = ["#38BDF8", "#F472B6", "#34D399", "#818CF8"]

    fig = go.Figure()

    for col, color in zip(cols, colors):
        if col in df.columns:
            fig.add_trace(
                go.Box(
                    y=df[col],
                    name=labels.get(col, col),
                    marker_color=color,
                    boxmean="sd",
                    jitter=0.3,
                    pointpos=-1.8,
                    boxpoints="all",
                )
            )

    fig.update_layout(
        title={
            "text": "<b>Score Distribution & Variance</b>",
            "font": {"size": 16, "color": "#F3F4F6"},
        },
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        yaxis=dict(
            title="Score (0 - 100)",
            range=[0, 105],
            gridcolor="rgba(255, 255, 255, 0.08)",
            tickfont=dict(color="#9CA3AF"),
            titlefont=dict(color="#D1D5DB"),
        ),
        xaxis=dict(
            tickfont=dict(color="#E5E7EB", size=12),
            gridcolor=BG_TRANSPARENT,
        ),
        margin=dict(l=30, r=20, t=45, b=30),
        height=340,
        showlegend=False,
    )
    return fig


def create_scatter_plot(df: pd.DataFrame) -> go.Figure:
    """Creates an interactive 2D scatter of Prompt Adherence vs Visual Realism."""
    if df.empty or "adherence_score" not in df.columns or "realism_score" not in df.columns:
        return go.Figure()

    # Shorten prompt for tooltip hover
    df_plot = df.copy()
    df_plot["short_prompt"] = df_plot["prompt"].apply(
        lambda p: p[:70] + "..." if isinstance(p, str) and len(p) > 70 else str(p)
    )

    fig = px.scatter(
        df_plot,
        x="adherence_score",
        y="realism_score",
        color="hallucination_score",
        color_continuous_scale="Viridis",
        hover_data=["short_prompt", "final_score", "hallucination_score"],
        labels={
            "adherence_score": "Prompt Adherence Score",
            "realism_score": "Visual Realism Score",
            "hallucination_score": "Hallucination Freedom",
        },
    )

    # Reference crosshairs at 50/50
    fig.add_hline(y=50, line_dash="dash", line_color="rgba(255, 255, 255, 0.15)")
    fig.add_vline(x=50, line_dash="dash", line_color="rgba(255, 255, 255, 0.15)")

    fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="#FFFFFF")))

    fig.update_layout(
        title={
            "text": "<b>Adherence vs. Realism Landscape</b>",
            "font": {"size": 16, "color": "#F3F4F6"},
        },
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        xaxis=dict(
            range=[0, 105],
            gridcolor="rgba(255, 255, 255, 0.08)",
            tickfont=dict(color="#9CA3AF"),
            titlefont=dict(color="#D1D5DB"),
        ),
        yaxis=dict(
            range=[0, 105],
            gridcolor="rgba(255, 255, 255, 0.08)",
            tickfont=dict(color="#9CA3AF"),
            titlefont=dict(color="#D1D5DB"),
        ),
        margin=dict(l=30, r=20, t=45, b=30),
        height=340,
        coloraxis_colorbar=dict(
            title=dict(text="Hallucination<br>Score", font=dict(size=11, color="#D1D5DB")),
            tickfont=dict(color="#9CA3AF", size=10),
            thickness=12,
        ),
    )
    return fig


def create_penalty_breakdown_chart(df: pd.DataFrame) -> go.Figure:
    """Aggregates and visualizes the breakdown of hallucination penalties across the dataset."""
    missing_count = sum(df["missing"].apply(lambda m: len(m.split(", ")) if m and m != "None" else 0)) if "missing" in df else 0
    extra_count = sum(df["extra"].apply(lambda e: len(e.split(", ")) if e and e != "None" else 0)) if "extra" in df else 0
    color_mismatch = int(df["color_mismatches"].sum()) if "color_mismatches" in df else 0
    anatomy_anomalies = int((df["anatomy_anomaly_score"] > 0).sum()) if "anatomy_anomaly_score" in df else 0

    categories = [
        "Missing Prompt Objects",
        "Extra Hallucinated Objects",
        "Color / Attribute Mismatches",
        "Anatomical Distortions",
    ]
    counts = [missing_count, extra_count, color_mismatch, anatomy_anomalies]
    colors = ["#EF4444", "#F59E0B", "#3B82F6", "#8B5CF6"]

    fig = go.Figure(
        go.Bar(
            x=counts,
            y=categories,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.2)", width=1)),
            text=counts,
            textposition="auto",
            textfont=dict(color="#FFFFFF", size=12, family="Inter, sans-serif"),
        )
    )

    fig.update_layout(
        title={
            "text": "<b>Hallucination Incident Breakdown</b>",
            "font": {"size": 16, "color": "#F3F4F6"},
        },
        paper_bgcolor=BG_TRANSPARENT,
        plot_bgcolor=BG_TRANSPARENT,
        xaxis=dict(
            title="Total Incidents Detected",
            gridcolor="rgba(255, 255, 255, 0.08)",
            tickfont=dict(color="#9CA3AF"),
            titlefont=dict(color="#D1D5DB"),
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(color="#E5E7EB", size=12),
            gridcolor=BG_TRANSPARENT,
        ),
        margin=dict(l=30, r=20, t=45, b=30),
        height=260,
    )
    return fig
