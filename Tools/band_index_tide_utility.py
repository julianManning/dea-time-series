"""
Band Index Tide Modelling (FES2022 via eo-tides, DEA Sandbox)

Modelled tide height at the exact acquisition time of every scene, at each polygon's centroid,
so each scene can later be kept or removed on its tidal state. Uses the global ocean tide models
installed on the DEA Sandbox (``/var/share/tide_models``) through ``eo_tides.model.model_tides``.

Key Features:
- One point per polygon (centroid, WGS84), one modelled height per scene time
  (``Tide_Model_m_MSL``, metres relative to mean sea level), optionally the tide phase
  (high / low, flow / ebb).
- Tide coverage per polygon: the tide heights the satellite actually observed against the full
  modelled tide range over the analysis period (spread, low / high offset), showing whether a
  sensor systematically misses part of the tidal cycle (e.g. never sees high tide).
- No imagery is loaded; tides take seconds per polygon and are recomputed each run.

Vertical datum: model heights are relative to **MSL**, not LAT. At the Brisbane Bar MSL is
1.32 m LAT, so MHWN (1.84 m LAT) is ~ +0.52 m MSL. Models exclude surge / river level.

Author: Julian Manning
Created: October 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
from pathlib import Path
from typing import Optional

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd

# ---------------- Visualisation ----------------
import matplotlib.pyplot as plt


# ====================================================================================================
# CONSTANTS
# ====================================================================================================

SANDBOX_TIDE_DIRECTORY = "/var/share/tide_models"
TIDE_COLUMN = "Tide_Model_m_MSL"
PHASE_COLUMN = "Tide_Phase"
MODEL_COLUMN = "Tide_Model"            # model name stored with the heights (cache reuse check)
LAT_COLUMN = "Tide_Model_m_LAT"        # same height on the reference gauge's chart datum (LAT)


# ====================================================================================================
# MODELLING
# ====================================================================================================

def polygon_points(gdf) -> pd.DataFrame:
    """
    Centroid of every polygon in WGS84 (computed in a projected CRS first).

    Returns:
        pd.DataFrame: ``Poly_ID``, ``Lon``, ``Lat``.
    """
    projected = gdf if gdf.crs.is_projected else gdf.to_crs(gdf.estimate_utm_crs())
    pts = projected.geometry.centroid.to_crs(4326)
    return pd.DataFrame({"Poly_ID": gdf["Poly_ID"].values, "Lon": pts.x.values, "Lat": pts.y.values})


def model_point_tides(lon: float, lat: float, times, model: str = "FES2022",
                      directory: str = SANDBOX_TIDE_DIRECTORY, phases: bool = False) -> pd.DataFrame:
    """
    Modelled tide height (m MSL) at one point for a set of UTC times.

    Args:
        lon (float): Longitude (WGS84).
        lat (float): Latitude (WGS84).
        times (array-like): UTC times (naive).
        model (str, optional): eo-tides model name. Defaults to ``"FES2022"``.
        directory (str, optional): Tide model directory. Defaults to the Sandbox path.
        phases (bool, optional): Also return the tide phase (needs ``eo_tides.model.model_phases``).

    Returns:
        pd.DataFrame: ``time``, ``Tide_Model_m_MSL`` and (optionally) ``Tide_Phase``, one row per
        unique input time.
    """
    from eo_tides.model import model_tides

    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(times))).unique()).sort_values()
    if len(t) == 0:
        return pd.DataFrame(columns=["time", TIDE_COLUMN])
    df = model_tides(x=lon, y=lat, time=t, model=model, directory=directory, extrapolate=True)
    out = (df.reset_index()[["time", "tide_height"]]
           .rename(columns={"tide_height": TIDE_COLUMN}))
    if phases:
        try:
            from eo_tides.model import model_phases
            ph = model_phases(x=lon, y=lat, time=t, model=model, directory=directory).reset_index()
            col = "tide_phase" if "tide_phase" in ph else [c for c in ph.columns if "phase" in c][0]
            out = out.merge(ph[["time", col]].rename(columns={col: PHASE_COLUMN}), on="time", how="left")
        except Exception as exc:  # older eo-tides without model_phases
            print(f"\x1b[93m⚠️ Tide phase not available ({exc}); heights only.\x1b[0m")
    out["time"] = pd.to_datetime(out["time"])
    return out


def tag_scene_tides(results: dict, gdf, model: str = "FES2022", directory: str = SANDBOX_TIDE_DIRECTORY,
                    phases: bool = False, verbose: bool = True) -> dict:
    """
    Add the modelled tide at acquisition time to every scene table (in place).

    Args:
        results (dict): Output of ``run_all`` (``"scenes"`` -> ``{(sensor, Poly_ID): table}``).
        gdf (gpd.GeoDataFrame): Polygons (``Poly_ID`` column).
        model (str, optional): eo-tides model name. Defaults to ``"FES2022"``.
        directory (str, optional): Tide model directory.
        phases (bool, optional): Also add ``Tide_Phase``.
        verbose (bool, optional): Print one line per polygon.

    Returns:
        dict: ``results`` with ``Tide_Model_m_MSL`` (and ``Tide_Phase``) on every scene row.
    """
    pts = polygon_points(gdf).set_index("Poly_ID")
    for key, df in results["scenes"].items():
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        sensor, pid = key
        p = pts.loc[pid]
        if has_tides(df, model, phases):
            if verbose:
                print(f"♻️  {sensor} | {pid}: {model} tide already in the scene cache — reused")
            continue
        tides = model_point_tides(p["Lon"], p["Lat"], df["Datetime_UTC"], model, directory, phases)
        drop = [c for c in (TIDE_COLUMN, PHASE_COLUMN, MODEL_COLUMN, LAT_COLUMN) if c in df]
        merged = (df.drop(columns=drop)
                  .assign(_t=pd.to_datetime(df["Datetime_UTC"]))
                  .merge(tides.rename(columns={"time": "_t"}), on="_t", how="left")
                  .drop(columns="_t"))
        merged[MODEL_COLUMN] = model
        results["scenes"][key] = merged
        if verbose:
            h = merged.drop_duplicates("Datetime_UTC")[TIDE_COLUMN]
            print(f"🌊 {sensor} | {pid}: {model} at ({p['Lon']:.4f}, {p['Lat']:.4f}) — "
                  f"{h.notna().sum()}/{len(h)} scenes, {h.min():+.2f} to {h.max():+.2f} m MSL")
    return results


def add_lat_heights(results: dict, msl_above_lat: Optional[float]) -> dict:
    """
    Add ``Tide_Model_m_LAT`` = ``Tide_Model_m_MSL`` + ``msl_above_lat`` to every scene table.

    ``msl_above_lat`` is the height of mean sea level above lowest astronomical tide at the
    reference gauge (Brisbane Bar: 1.32 m). Recomputed every run, so changing the setting needs
    no re-modelling. ``None`` removes the column.
    """
    for key, df in results["scenes"].items():
        if not isinstance(df, pd.DataFrame) or TIDE_COLUMN not in df:
            continue
        if msl_above_lat is None:
            results["scenes"][key] = df.drop(columns=[LAT_COLUMN], errors="ignore")
        else:
            df[LAT_COLUMN] = df[TIDE_COLUMN] + float(msl_above_lat)
    return results


def has_tides(df: pd.DataFrame, model: str, phases: bool = False) -> bool:
    """True if a scene table already carries a complete tide from ``model`` (and phases if asked)."""
    if TIDE_COLUMN not in df or MODEL_COLUMN not in df:
        return False
    if not (df[MODEL_COLUMN] == model).all() or df[TIDE_COLUMN].isna().all():
        return False
    return not phases or PHASE_COLUMN in df


# ====================================================================================================
# TIDE COVERAGE (what the satellite saw vs the full tidal range)
# ====================================================================================================

def tide_coverage(scenes: dict, gdf, time_ranges: dict, sensor_labels: dict, model: str = "FES2022",
                  directory: str = SANDBOX_TIDE_DIRECTORY, freq: str = "1h") -> pd.DataFrame:
    """
    Observed vs full modelled tide range per polygon and sensor.

    The full range is modelled every ``freq`` over the sensor's time range. Observed = kept scenes
    (``Passes_QA``) and all scenes. ``Spread`` = observed range / full range; ``Low_Offset`` /
    ``High_Offset`` = share of the full range never observed below / above (after Bishop-Taylor et
    al. 2019). A large ``High_Offset`` means high tides are under-represented in the series.

    Args:
        scenes (dict): ``{(sensor, Poly_ID): scene table}`` with ``Tide_Model_m_MSL``.
        gdf (gpd.GeoDataFrame): Polygons.
        time_ranges (dict): ``{sensor: (start, end)}``.
        sensor_labels (dict): ``{sensor: label}``.
        model (str, optional): eo-tides model name.
        directory (str, optional): Tide model directory.
        freq (str, optional): Step of the full-range series. Defaults to ``"1h"``.

    Returns:
        pd.DataFrame: one row per sensor x polygon.
    """
    from band_index_stats_utility import range_bounds

    pts = polygon_points(gdf).set_index("Poly_ID")
    rows = []
    for (sensor, pid), df in scenes.items():
        if not isinstance(df, pd.DataFrame) or df.empty or TIDE_COLUMN not in df:
            continue
        rs, re_ = range_bounds(time_ranges[sensor])
        full_t = pd.date_range(str(rs), f"{re_} 23:59", freq=freq)
        p = pts.loc[pid]
        full = model_point_tides(p["Lon"], p["Lat"], full_t, model, directory)[TIDE_COLUMN]
        sc = df.drop_duplicates("Datetime_UTC")
        lo, hi = full.min(), full.max()
        rng = hi - lo
        row = {"Sensor": sensor_labels[sensor], "Poly_ID": pid, "Model": model,
               "Full_Min": lo, "Full_Max": hi, "Full_Mean": full.mean()}
        for tag, sel in (("All", sc), ("Kept", sc[sc["Passes_QA"]])):
            h = sel[TIDE_COLUMN].dropna()
            row.update({
                f"{tag}_N": len(h), f"{tag}_Min": h.min(), f"{tag}_Max": h.max(), f"{tag}_Mean": h.mean(),
                f"{tag}_Spread": (h.max() - h.min()) / rng if len(h) and rng > 0 else np.nan,
                f"{tag}_Low_Offset": (h.min() - lo) / rng if len(h) and rng > 0 else np.nan,
                f"{tag}_High_Offset": (hi - h.max()) / rng if len(h) and rng > 0 else np.nan,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def plot_tide_coverage(scene_df: pd.DataFrame, full_min: float, full_max: float, title: str = "",
                       limit: Optional[float] = None, save_path=None, show=True):
    """Modelled tide at each scene (kept vs removed) with the full modelled range and an optional limit."""
    d = scene_df.drop_duplicates("Datetime_UTC").sort_values("Datetime_UTC")
    kept = d[d["Passes_QA"]]
    removed = d[~d["Passes_QA"]]
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [4, 1]}, sharey=True)
    ax.axhspan(full_min, full_max, color="#1ABDC9", alpha=0.08, label="full modelled range")
    ax.plot(pd.to_datetime(removed["Solar_Date"]), removed[TIDE_COLUMN], "x", ms=3, color="#B0B0B0",
            label=f"removed ({len(removed)})")
    ax.plot(pd.to_datetime(kept["Solar_Date"]), kept[TIDE_COLUMN], "o", ms=3, color="#005581",
            label=f"kept ({len(kept)})")
    bins = np.linspace(full_min, full_max, 25)
    axh.hist(kept[TIDE_COLUMN].dropna(), bins=bins, orientation="horizontal", color="#005581", alpha=0.7)
    if limit is not None:
        for a in (ax, axh):
            a.axhline(limit, color="#D9822B", ls="--", lw=1.2)
        ax.plot([], [], color="#D9822B", ls="--", label=f"limit {limit:+.2f} m MSL")
    ax.set_ylabel("Modelled tide at acquisition (m MSL)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left", ncol=4)
    axh.set_xlabel("Kept scenes")
    ax.set_title(title)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show() if show else plt.close(fig)
