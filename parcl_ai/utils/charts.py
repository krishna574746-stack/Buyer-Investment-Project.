"""Plotly chart factory for Parcl AI dark theme."""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

PALETTE = ["#00e5ff", "#a855f7", "#ec4899", "#f59e0b", "#10b981",
           "#3b82f6", "#f97316", "#8b5cf6"]

LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Syne, sans-serif", color="#e2e8f0"),
    margin=dict(l=20, r=20, t=40, b=20),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.05)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.05)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.08)"),
)


def _apply(fig):
    fig.update_layout(**LAYOUT)
    return fig


def bar_chart(df, x, y, color=None, title="", color_seq=None):
    color_seq = color_seq or PALETTE
    fig = px.bar(df, x=x, y=y, color=color, title=title,
                 color_discrete_sequence=color_seq, barmode="group")
    fig.update_traces(marker_line_width=0)
    return _apply(fig)


def pie_chart(df, names, values, title=""):
    fig = px.pie(df, names=names, values=values, title=title,
                 color_discrete_sequence=PALETTE, hole=0.5)
    fig.update_traces(textposition="inside", textinfo="percent+label",
                      marker=dict(line=dict(color="rgba(0,0,0,0.4)", width=1)))
    return _apply(fig)


def scatter_2d(df, x, y, color, title="", hover=None):
    fig = px.scatter(df, x=x, y=y, color=color, title=title,
                     hover_data=hover, color_discrete_sequence=PALETTE,
                     opacity=0.75)
    fig.update_traces(marker=dict(size=6, line=dict(width=0)))
    return _apply(fig)


def scatter_3d(df, x, y, z, color, title=""):
    fig = px.scatter_3d(df, x=x, y=y, z=z, color=color, title=title,
                        color_discrete_sequence=PALETTE, opacity=0.8)
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Syne, sans-serif", color="#e2e8f0"),
        scene=dict(
            xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
            zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)"),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def line_chart(df, x, y, color=None, title=""):
    fig = px.line(df, x=x, y=y, color=color, title=title,
                  color_discrete_sequence=PALETTE)
    fig.update_traces(line=dict(width=2))
    return _apply(fig)


def histogram(df, x, color=None, title="", nbins=30):
    fig = px.histogram(df, x=x, color=color, title=title,
                       color_discrete_sequence=PALETTE, nbins=nbins, barmode="overlay")
    fig.update_traces(opacity=0.8, marker_line_width=0)
    return _apply(fig)


def heatmap(corr_df, title="Correlation Matrix"):
    fig = px.imshow(corr_df, title=title, color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Syne, sans-serif", color="#e2e8f0"),
                      margin=dict(l=20, r=20, t=40, b=20))
    return fig


def elbow_plot(K, inertias, sil_scores):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(K), y=inertias, mode="lines+markers",
                             name="Inertia", line=dict(color="#00e5ff", width=2),
                             marker=dict(size=7)))
    fig.add_trace(go.Scatter(x=list(K), y=sil_scores, mode="lines+markers",
                             name="Silhouette", yaxis="y2",
                             line=dict(color="#a855f7", width=2, dash="dash"),
                             marker=dict(size=7)))
    fig.update_layout(
        title="Elbow & Silhouette Analysis",
        yaxis2=dict(overlaying="y", side="right",
                    gridcolor="rgba(255,255,255,0.05)",
                    zerolinecolor="rgba(255,255,255,0.05)"),
        **LAYOUT,
    )
    return fig


def radar_chart(categories, values_dict, title="Segment Radar"):
    fig = go.Figure()
    colors = PALETTE
    for i, (seg, vals) in enumerate(values_dict.items()):
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]],
            theta=categories + [categories[0]],
            name=seg,
            fill="toself",
            fillcolor=colors[i % len(colors)].replace(")", ",0.15)").replace("rgb", "rgba").replace("#", ""),
            line=dict(color=colors[i % len(colors)], width=2),
        ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, gridcolor="rgba(255,255,255,0.08)"),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Syne, sans-serif", color="#e2e8f0"),
        title=title,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def treemap(df, path, values, title=""):
    fig = px.treemap(df, path=path, values=values, title=title,
                     color_discrete_sequence=PALETTE)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Syne, sans-serif", color="#e2e8f0"),
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def geo_map(df, locations, color, title="", scope="world"):
    fig = px.choropleth(df, locations=locations, color=color,
                        locationmode="country names", title=title,
                        color_continuous_scale=[[0, "#0d0d1a"], [0.5, "#a855f7"], [1, "#00e5ff"]])
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        geo=dict(bgcolor="rgba(0,0,0,0)", showframe=False,
                 showcoastlines=True, coastlinecolor="rgba(255,255,255,0.1)",
                 landcolor="rgba(255,255,255,0.04)"),
        font=dict(family="Syne, sans-serif", color="#e2e8f0"),
        title=title,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def violin(df, x, y, color=None, title=""):
    fig = px.violin(df, x=x, y=y, color=color, title=title,
                    color_discrete_sequence=PALETTE, box=True)
    return _apply(fig)


def box_plot(df, x, y, color=None, title=""):
    fig = px.box(df, x=x, y=y, color=color, title=title,
                 color_discrete_sequence=PALETTE)
    return _apply(fig)


def sunburst(df, path, values, title=""):
    fig = px.sunburst(df, path=path, values=values, title=title,
                      color_discrete_sequence=PALETTE)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Syne, sans-serif", color="#e2e8f0"),
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig
