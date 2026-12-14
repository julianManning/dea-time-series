"""
Band Index Plotting & Visual QA

Figures for checking inputs and reading the per-polygon time series produced by the
band index workflow. All functions take the tidy tables written by the pipeline, so
figures can be regenerated from the CSVs without reloading imagery.

Key Features:
- Interactive ROI preview (Folium): polygons by type on five switchable basemaps, with
  tooltips (ID, name, type, area), labels, fullscreen and measuring tools.
- True-colour and index previews for a few seeded-random QA scenes, with the polygon
  outline, so the cloud mask and edge pixels can be checked by eye.
- Scene-level time series (mean with P10-P90 band) overlaid with a period aggregate.
- Landsat vs Sentinel-2 comparison for the same polygon and index.
- Valid-fraction timeline to show where polygon QA removed scenes.

Author: Julian Manning
Created: October 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
from pathlib import Path
from typing import Optional, Union

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd
import xarray as xr

# ---------------- Visualisation ----------------
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

# ---------------- Local ----------------
from band_index_catalogue_utility import index_info


# ====================================================================================================
# CONSTANTS
# ====================================================================================================

SENSOR_COLOURS = {"Landsat": "#005581", "Sentinel-2": "#1ABDC9"}
AGG_COLOUR = "#D9822B"
FAIL_COLOUR = "#B0B0B0"


def _save(fig, save_path, dpi=300):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor="white")


# ====================================================================================================
# INPUT QA
# ====================================================================================================

# Basemaps offered in the layer switcher (first = shown on open). Explicit URLs, so any folium version works.
ROI_BASEMAPS = (
    ("Esri World Imagery", "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
     "Tiles © Esri, Maxar, Earthstar Geographics"),
    ("Esri World Topo", "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
     "Tiles © Esri"),
    ("OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap contributors"),
    ("CartoDB Positron", "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
     "© OpenStreetMap contributors © CARTO"),
    ("CartoDB Dark Matter", "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
     "© OpenStreetMap contributors © CARTO"),
)
_TYPE_COLOURS = ("#FF6A00", "#1ABDC9", "#E6194B", "#3CB44B", "#FFE119", "#911EB4", "#F032E6", "#46F0F0")


def preview_roi_map(gdf, label_field: str = "Poly_ID", type_field: str = "Poly_Type",
                    area_crs: Optional[str] = None, save_path=None):
    """
    Interactive ROI preview: every study polygon on a switchable basemap (Folium).

    Inputs: polygons from ``read_polygons`` (any CRS; reprojected to EPSG:4326 for display)
    Outputs: folium.Map (display it in the notebook); optional standalone HTML at ``save_path``
    CRS / units: area in the tooltip is in ha, computed in ``area_crs`` (default: the polygons' UTM zone)
    Nodata: empty geometries are skipped
    Notes: one colour per polygon type (e.g. Control / Test); layer switcher with five basemaps
        (Esri imagery default), fullscreen and distance / area measuring tools, combined extent box.
        GitHub's notebook preview does not run the map; it is interactive in Jupyter and in the HTML.
    """
    import folium
    from folium import plugins

    if gdf is None or gdf.empty:
        raise ValueError("No polygons to map.")
    if gdf.crs is None:
        raise ValueError("Polygons have no CRS.")
    shown = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    metric = shown.to_crs(area_crs or shown.estimate_utm_crs())
    shown["Area_ha"] = (metric.area / 1e4).round(2)
    shown = shown.to_crs(4326)
    minx, miny, maxx, maxy = shown.total_bounds

    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=12, tiles=None,
                   control_scale=True)
    for i, (name, url, attr) in enumerate(ROI_BASEMAPS):
        folium.TileLayer(tiles=url, attr=attr, name=name, overlay=False, control=True, show=(i == 0)).add_to(m)

    fields = [c for c in ("Poly_ID", "Poly_Name", type_field, "Area_ha") if c in shown]
    types = list(dict.fromkeys(shown[type_field].astype(str))) if type_field in shown else ["All"]
    for k, t in enumerate(types):
        part = shown[shown[type_field].astype(str) == t] if type_field in shown else shown
        colour = _TYPE_COLOURS[k % len(_TYPE_COLOURS)]
        folium.GeoJson(
            part[fields + ["geometry"]].to_json(), name=f"{t} (n = {len(part)})",
            style_function=lambda _, c=colour: {"color": c, "weight": 2, "fillColor": c, "fillOpacity": 0.15},
            highlight_function=lambda _: {"weight": 4, "fillOpacity": 0.35},
            tooltip=folium.GeoJsonTooltip(fields=fields),
        ).add_to(m)
    labels = folium.FeatureGroup(name=f"Labels ({label_field})", show=True)
    for _, r in shown.iterrows():
        p = r.geometry.representative_point()
        folium.Marker([p.y, p.x], icon=folium.DivIcon(
            html=f'<div style="font-size:11px;font-weight:bold;color:white;text-shadow:0 0 3px black;">'
                 f'{r[label_field]}</div>')).add_to(labels)
    labels.add_to(m)
    folium.Rectangle(bounds=[[miny, minx], [maxy, maxx]], color="#FFFFFF", weight=1, dash_array="6",
                     fill=False, tooltip="Combined extent", name="Combined extent").add_to(m)

    plugins.Fullscreen().add_to(m)
    plugins.MeasureControl(primary_length_unit="meters", primary_area_unit="hectares").add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(30, 30))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        m.save(str(save_path))
    return m


def pick_qa_dates(scene_df: pd.DataFrame, n: int = 4, seed: int = 42, qa_only: bool = True) -> list:
    """
    Seeded random selection of scene dates for visual QA (reproducible).

    Args:
        scene_df (pd.DataFrame): Scene table for one polygon / sensor.
        n (int, optional): Number of dates. Defaults to 4.
        seed (int, optional): Random seed. Defaults to 42.
        qa_only (bool, optional): Draw only from QA-passing scenes. Defaults to True.

    Returns:
        list: Sorted solar dates.
    """
    df = scene_df[scene_df["Passes_QA"]] if qa_only else scene_df
    dates = pd.Series(sorted(df["Solar_Date"].unique()))
    if dates.empty:
        return []
    picks = dates.sample(n=min(n, len(dates)), random_state=seed)
    return sorted(picks.tolist())


def _rgb_array(ds_t, low=2, high=98):
    rgb = np.dstack([ds_t[b].values for b in ("red", "green", "blue")]).astype(float)
    if np.isnan(rgb).all():
        return np.ones_like(rgb)
    lo, hi = np.nanpercentile(rgb, low), np.nanpercentile(rgb, high)
    rgb = np.clip((rgb - lo) / (hi - lo if hi > lo else 1), 0, 1)
    rgb[np.isnan(rgb)] = 1.0
    return rgb


def plot_preview_scenes(preview: xr.Dataset, index: str, title: str = "", save_path=None, show=True):
    """
    True colour (top) and index map (bottom) for each preview date, polygon outlined.

    Args:
        preview (xr.Dataset): Output of ``load_preview_scenes``.
        index (str): Index to map.
        title (str, optional): Figure title.
        save_path (str | Path, optional): PNG path.
        show (bool, optional): Display the figure.
    """
    n = preview.sizes["time"]
    vmin, vmax = index_info(index)["range"] or np.nanpercentile(
        preview[index].where(preview["mask"]).values, [2, 98])   # spyndex indices have no fixed range
    extent = [float(preview.x.min()), float(preview.x.max()),
              float(preview.y.min()), float(preview.y.max())]
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8), squeeze=False, layout="constrained")
    mask = preview["mask"].values.astype(float)
    for j in range(n):
        ds_t = preview.isel(time=j)
        date = pd.Timestamp(ds_t.time.values).strftime("%Y-%m-%d %H:%M")
        axes[0, j].imshow(_rgb_array(ds_t), extent=extent)
        im = axes[1, j].imshow(ds_t[index].where(preview["mask"]).values, extent=extent,
                               cmap="RdYlGn", vmin=vmin, vmax=vmax)
        for ax in (axes[0, j], axes[1, j]):
            ax.contour(preview.x, preview.y, mask, levels=[0.5], colors="black", linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
        axes[0, j].set_title(f"{date} (UTC)")
    fig.colorbar(im, ax=axes[1, :].tolist(), shrink=0.7, label=index)
    fig.suptitle(title)
    _save(fig, save_path)
    plt.show() if show else plt.close(fig)


# ====================================================================================================
# TIME SERIES
# ====================================================================================================

def plot_index_time_series(
    scene_df: pd.DataFrame,
    index: str,
    agg_df: Optional[pd.DataFrame] = None,
    agg_column: str = "Scene_Mean_Mean",
    sensor_label: str = "Landsat",
    title: str = "",
    save_path=None,
    show=True,
):
    """
    Per-scene polygon mean with P10-P90 range, QA-failed scenes in grey, optional aggregate line.

    Args:
        scene_df (pd.DataFrame): Scene table for one polygon / sensor (all scenes).
        index (str): Index to plot.
        agg_df (pd.DataFrame, optional): Aggregated table (monthly / yearly) for the same polygon.
        agg_column (str, optional): Aggregate statistic to draw. Defaults to ``Scene_Mean_Mean``.
        sensor_label (str, optional): Used for colour and legend.
        title (str, optional): Figure title.
        save_path (str | Path, optional): PNG path.
        show (bool, optional): Display the figure.
    """
    d = scene_df[scene_df["Index"] == index].sort_values("Datetime_UTC")
    ok, bad = d[d["Passes_QA"]], d[~d["Passes_QA"]]
    colour = SENSOR_COLOURS.get(sensor_label, "#005581")
    x_ok = pd.to_datetime(ok["Solar_Date"])

    fig, ax = plt.subplots(figsize=(13, 5))
    if {"P10", "P90"}.issubset(ok.columns):
        ax.vlines(x_ok, ok["P10"], ok["P90"], color=colour, alpha=0.25, linewidth=1,
                  label="P10–P90 within polygon")
    ax.plot(x_ok, ok["Mean"], "o", ms=3, color=colour, label=f"{sensor_label} scene mean (QA pass)")
    if len(bad):
        ax.plot(pd.to_datetime(bad["Solar_Date"]), bad["Mean"], "x", ms=3, color=FAIL_COLOUR,
                label="Scene mean (QA fail, excluded)")
    if agg_df is not None and len(agg_df):
        a = agg_df[agg_df["Index"] == index].sort_values("Period_Start")
        mid = pd.to_datetime(a["Period_Start"]) + (pd.to_datetime(a["Period_End"])
                                                   - pd.to_datetime(a["Period_Start"])) / 2
        ax.plot(mid, a[agg_column], "-", color=AGG_COLOUR, linewidth=1.8,
                label=f"{a['Period'].iloc[0] if len(a) else ''} {agg_column}")
    ax.set_ylabel(f"{index} — {index_info(index)['name']}", fontsize=9)
    ax.set_xlabel("Solar date")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(title)
    _save(fig, save_path)
    plt.show() if show else plt.close(fig)


def plot_sensor_comparison(
    agg_tables: dict,
    index: str,
    column: str = "Scene_Mean_Mean",
    title: str = "",
    save_path=None,
    show=True,
):
    """
    Overlay the same aggregate (e.g. monthly mean) from several sensors for one polygon.

    Args:
        agg_tables (dict): ``{sensor_label: aggregated DataFrame}`` for one polygon.
        index (str): Index to plot.
        column (str, optional): Statistic column. Defaults to ``Scene_Mean_Mean``.
        title (str, optional): Figure title.
        save_path (str | Path, optional): PNG path.
        show (bool, optional): Display the figure.
    """
    fig, ax = plt.subplots(figsize=(13, 5))
    for label, df in agg_tables.items():
        if df is None or df.empty:
            continue
        a = df[df["Index"] == index].sort_values("Period_Start")
        ax.plot(pd.to_datetime(a["Period_Start"]), a[column], "-o", ms=2.5, linewidth=1.2,
                color=SENSOR_COLOURS.get(label), label=label)
    ax.set_ylabel(f"{index} ({column})")
    ax.set_xlabel("Period start")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title)
    _save(fig, save_path)
    plt.show() if show else plt.close(fig)


def plot_valid_fraction(scene_df: pd.DataFrame, min_valid_fraction: float, title: str = "",
                        save_path=None, show=True):
    """
    Valid-pixel fraction inside the polygon for every scene, with the QA threshold.

    Args:
        scene_df (pd.DataFrame): Scene table for one polygon / sensor.
        min_valid_fraction (float): QA threshold used in the run.
        title (str, optional): Figure title.
        save_path (str | Path, optional): PNG path.
        show (bool, optional): Display the figure.
    """
    first_index = scene_df["Index"].iloc[0]
    d = scene_df[scene_df["Index"] == first_index].sort_values("Datetime_UTC")
    fig, ax = plt.subplots(figsize=(13, 3))
    colours = np.where(d["Passes_QA"], "#005581", FAIL_COLOUR)
    ax.scatter(pd.to_datetime(d["Solar_Date"]), d["Valid_Fraction"], s=6, c=colours)
    ax.axhline(min_valid_fraction, color=AGG_COLOUR, linestyle="--", linewidth=1,
               label=f"QA threshold = {min_valid_fraction:.2f}")
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Valid fraction")
    ax.legend(fontsize=8)
    n_pass = int(d["Passes_QA"].sum())
    ax.set_title(f"{title}  —  {n_pass} of {len(d)} scenes pass")
    _save(fig, save_path)
    plt.show() if show else plt.close(fig)
