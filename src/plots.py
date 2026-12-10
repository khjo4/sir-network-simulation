"""الرسوم البيانية: الشبكة ومنحنيات الوباء."""

from __future__ import annotations

from typing import Dict, Optional, Set

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

STATE_COLORS = {"S": "#0284c7", "I": "#dc2626", "R": "#16a34a"}
STATE_LABELS = {
    "S": "قابل للإصابة (S)",
    "I": "مصاب (I)",
    "R": "متعافٍ (R)",
}
PLOT_FONT = dict(family="Cairo, sans-serif", size=13, color="#d1fae5")
PLOT_BG = "#101a16"
PLOT_PAPER = "#0c1612"
LEGEND_BOTTOM = dict(
    orientation="h",
    yanchor="top",
    y=-0.18,
    xanchor="center",
    x=0.5,
    bgcolor="rgba(12,22,18,0.9)",
    bordercolor="rgba(52,211,153,0.25)",
    borderwidth=1,
    font=dict(family="Cairo, sans-serif", size=12, color="#d1fae5"),
)
TITLE_STYLE = dict(x=0.5, xanchor="center", y=0.98, yanchor="top", pad=dict(b=12))
CHART_MARGIN = dict(l=50, r=30, t=70, b=100)
NET_COLORS = {
    "erdos_renyi": "#059669",
    "watts_strogatz": "#10b981",
    "barabasi_albert": "#047857",
}
NET_LABELS = {
    "erdos_renyi": "عشوائية",
    "watts_strogatz": "عالم صغير",
    "barabasi_albert": "خالية من المقياس",
}


def _sample_nodes(graph: nx.Graph, max_nodes: int, seed: int = 42) -> Set[int]:
    nodes = list(graph.nodes())
    if len(nodes) <= max_nodes:
        return set(nodes)
    rng = np.random.default_rng(seed) #seed لتجنب التطابق في المحاكاة.
    return set(int(n) for n in rng.choice(nodes, size=max_nodes, replace=False))


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def plot_network(
    graph: nx.Graph,
    states: Optional[Dict[int, str]] = None,
    max_display_nodes: int = 150,
    title: str = "الشبكة الاجتماعية",
    seed: int = 42,
) -> go.Figure:
    display_nodes = _sample_nodes(graph, max_display_nodes, seed=seed)
    sub = graph.subgraph(display_nodes).copy()
    pos = nx.spring_layout(sub, seed=seed, k=1.5 / np.sqrt(max(len(sub), 1)))

    edge_x, edge_y = [], []
    for u, v in sub.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    traces = [
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.7, color="#3f5f50"),
            hoverinfo="none",
            name="الروابط",
            showlegend=False,
        )
    ]
    states = states or {n: "S" for n in sub.nodes()}
    for key in ("S", "I", "R"):
        ids = [n for n in sub.nodes() if states.get(n, "S") == key]
        # دائماً نظهر S/I/R في المفتاح حتى لو العدد صفر
        if ids:
            # درجة العقدة في الشبكة الكاملة، لا في العيّنة المرسومة
            degrees = [int(graph.degree(n)) for n in ids]
            traces.append(
                go.Scatter(
                    x=[pos[n][0] for n in ids],
                    y=[pos[n][1] for n in ids],
                    mode="markers",
                    marker=dict(
                        size=[6 + 2 * np.log1p(d) for d in degrees],
                        color=STATE_COLORS[key],
                        line=dict(width=0.5, color="#0b1511"),
                    ),
                    text=[
                        f"الوكيل {n}<br>{STATE_LABELS[key]}<br>الدرجة: {d}"
                        for n, d in zip(ids, degrees)
                    ],
                    hoverinfo="text",
                    name=f"{STATE_LABELS[key]} ({len(ids)})",
                )
            )
        else:
            traces.append(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(size=10, color=STATE_COLORS[key]),
                    name=f"{STATE_LABELS[key]} (0)",
                    hoverinfo="skip",
                )
            )

    note = ""
    if graph.number_of_nodes() > max_display_nodes:
        note = (
            f" (عرض {len(display_nodes)} من {graph.number_of_nodes()}"
            " — الدرجة = درجة الشبكة الكاملة)"
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=title + note, **TITLE_STYLE),
        showlegend=True,
        hovermode="closest",
        margin=dict(l=30, r=30, t=70, b=100),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        font=PLOT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_PAPER,
        legend=LEGEND_BOTTOM,
        height=520,
    )
    return fig


def plot_degree_distribution(
    degree_distribution: Dict[int, int],
    title: str = "توزيع درجات العقد",
) -> go.Figure:
    if not degree_distribution:
        return go.Figure().update_layout(title=title)
    degrees = sorted(int(k) for k in degree_distribution.keys())
    counts = [
        int(degree_distribution.get(d, degree_distribution.get(str(d), 0)))
        for d in degrees
    ]
    fig = go.Figure(
        data=[go.Bar(x=degrees, y=counts, marker_color="#0f766e", name="العدد")]
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="الدرجة",
        yaxis_title="عدد العقد",
        font=PLOT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_PAPER,

        height=360,
    )
    return fig


def plot_sir_curves(
    history: pd.DataFrame,
    title: str = "منحنيات انتشار الوباء",
    show_peak: bool = True,
) -> go.Figure:
    fig = go.Figure()
    for col, name in (("S", "قابل للإصابة"), ("I", "مصاب"), ("R", "متعافٍ")):
        fig.add_trace(
            go.Scatter(
                x=history["time"],
                y=history[col],
                mode="lines",
                name=f"{name} ({col})",
                line=dict(color=STATE_COLORS[col], width=2.5),
            )
        )
    if show_peak and not history.empty and history["I"].max() > 0:
        idx = history["I"].idxmax()
        fig.add_vline(
            x=history.loc[idx, "time"],
            line_dash="dash",
            line_color="#E53935",
            annotation_text=f"الذروة = {int(history.loc[idx, 'I'])}",
            annotation_position="top",
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="الزمن (خطوة)",
        yaxis_title="عدد الأفراد",
        legend=LEGEND_BOTTOM,
        font=PLOT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_PAPER,
        margin=CHART_MARGIN,
        hovermode="x unified",
        height=480,
    )
    return fig


def plot_aggregated_sir(
    aggregated: pd.DataFrame,
    title: str = "متوسط المنحنيات مع فترة الثقة",
    show_ci: bool = True,
) -> go.Figure:
    fig = go.Figure()
    for prefix, name in (("S", "قابل للإصابة"), ("I", "مصاب"), ("R", "متعافٍ")):
        mean_col = f"{prefix}_mean"
        if mean_col not in aggregated.columns:
            continue
        color = STATE_COLORS[prefix]
        if show_ci and f"{prefix}_ci_low" in aggregated.columns:
            fig.add_trace(
                go.Scatter(
                    x=list(aggregated["time"]) + list(aggregated["time"][::-1]),
                    y=list(aggregated[f"{prefix}_ci_high"])
                    + list(aggregated[f"{prefix}_ci_low"][::-1]),
                    fill="toself",
                    fillcolor=_hex_to_rgba(color, 0.15),
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        fig.add_trace(
            go.Scatter(
                x=aggregated["time"],
                y=aggregated[mean_col],
                mode="lines",
                name=f"{name} (متوسط)",
                line=dict(color=color, width=2.5),
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="الزمن (خطوة)",
        yaxis_title="متوسط عدد الأفراد",
        legend=LEGEND_BOTTOM,
        margin=CHART_MARGIN,
        font=PLOT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_PAPER,
        hovermode="x unified",
        height=480,
    )
    return fig


def plot_comparison_curves(
    comparison: Dict[str, pd.DataFrame],
    metric: str = "I_mean",
    title: str = "مقارنة انتشار الإصابة بين الشبكات",
) -> go.Figure:
    fig = go.Figure()
    for net_type, df in comparison.items():
        col = metric if metric in df.columns else ("I_mean" if "I_mean" in df.columns else "I")
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df[col],
                mode="lines",
                name=NET_LABELS.get(net_type, net_type),
                line=dict(color=NET_COLORS.get(net_type, "#333"), width=2.5),
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="الزمن (خطوة)",
        yaxis_title="متوسط عدد المصابين",
        legend=LEGEND_BOTTOM,
        margin=CHART_MARGIN,

        font=PLOT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_PAPER,

        hovermode="x unified",
        height=500,
    )
    return fig


def plot_sensitivity_heatmap(
    df: pd.DataFrame,
    value_col: str = "attack_rate_mean",
    title: str = "تحليل الحساسية — معدل الهجوم",
) -> go.Figure:
    if df.empty:
        return go.Figure().update_layout(title=title)
    pivot = df.pivot(index="gamma", columns="beta", values=value_col)
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(i) for i in pivot.index],
            colorscale="YlOrRd",
            colorbar=dict(title="القيمة"),
            hovertemplate="β=%{x}<br>γ=%{y}<br>القيمة=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="احتمال العدوى β",
        yaxis_title="احتمال التعافي γ",
        height=400,
        font=PLOT_FONT,
        paper_bgcolor=PLOT_PAPER,
        plot_bgcolor=PLOT_BG,
    )
    return fig


def plot_attack_rate_by_network(
    df: pd.DataFrame,
    title: str = "معدل الهجوم حسب نوع الشبكة",
) -> go.Figure:
    fig = go.Figure()
    for net_type, group in df.groupby("network_type"):
        group = group.sort_values("beta")
        fig.add_trace(
            go.Scatter(
                x=group["beta"],
                y=group["attack_rate_mean"],
                error_y=dict(
                    type="data",
                    array=group["attack_rate_std"] if "attack_rate_std" in group else None,
                    visible=True,
                ),
                mode="lines+markers",
                name=NET_LABELS.get(str(net_type), str(net_type)),
                line=dict(color=NET_COLORS.get(str(net_type), "#333"), width=2.5),
                marker=dict(size=8),
            )
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        xaxis_title="احتمال العدوى β",
        yaxis_title="معدل الهجوم",
        legend=LEGEND_BOTTOM,
        margin=CHART_MARGIN,

        font=PLOT_FONT,
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PLOT_PAPER,

        height=480,
        yaxis=dict(range=[0, 1.05]),
    )
    return fig


def plot_metrics_bars(
    summary: pd.DataFrame,
    title: str = "مقارنة المؤشرات بين الشبكات",
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("معدل الهجوم", "ذروة الإصابة", "زمن الذروة"),
    )
    nets = list(summary["network_type"])
    display = [NET_LABELS.get(n, n) for n in nets]
    colors = ["#1565C0", "#6A1B9A", "#E65100"]
    for col, cidx in (
        ("attack_rate_mean", 1),
        ("peak_infected_mean", 2),
        ("time_to_peak_mean", 3),
    ):
        if col not in summary.columns:
            continue
        fig.add_trace(
            go.Bar(
                x=display,
                y=summary[col],
                marker_color=colors[: len(display)],
                showlegend=False,
            ),
            row=1,
            col=cidx,
        )
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=360,
        font=PLOT_FONT,
        paper_bgcolor=PLOT_PAPER,
        plot_bgcolor=PLOT_BG,
    )
    return fig
