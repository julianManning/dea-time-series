"""
Band Index Scene Cleaning Workflow

Post-processing of the per-scene polygon statistics written by the time-series workflow
(``*_Scene_Stats.csv``). Removes scenes that the cloud mask let through, scenes captured at a
high tide, flags months that rest on a single scene and checks for sensor steps between
platforms — without reloading any imagery.

Key Features:
- Scene-level decisions: a scene removed for cloud, outlier or tide is removed for every
  index (the contamination is in the scene, not in one index).
- Value filter: absolute floor on a reference index (e.g. NDVI scene mean < 0.1 = missed cloud)
  plus a one-sided robust outlier test against each scene's own ±window neighbours
  (median / MAD, drops only).
- Tide filter: gauge water level interpolated to each acquisition time; scenes above a level
  (m LAT) are removed; scenes outside the gauge record are flagged and kept or dropped by choice.
- Period outputs from the cleaned scenes with single-scene / low-confidence flags and a
  centred 3-month value for every month, plus the standard n-month / n-year aggregates.
- Platform step check from near-coincident pairs of scenes from two platforms (e.g. Landsat 7
  vs 8, 2013-2022 overlap): median paired difference, robust spread and a signed-rank test;
  optional additive harmonisation to a reference platform.

Author: Julian Manning
Created: October 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Union

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd

# ---------------- Visualisation ----------------
import matplotlib.pyplot as plt

# ---------------- Local ----------------
from band_index_stats_utility import aggregate_scene_stats, step_label


# ====================================================================================================
# CONSTANTS
# ====================================================================================================

MAD_TO_SD = 1.4826                     # MAD x 1.4826 = robust standard deviation (normal data)
STAT_COLUMNS = ["Mean", "Median", "Min", "Max", "P10", "P90"]   # shifted by platform offsets

DROP_COLOURS = {
    "kept": "#005581",
    "qa_fail": "#B0B0B0",
    "high_tide": "#1ABDC9",
    "low_value": "#C0392B",
    "outlier": "#D9822B",
    "regional_drop": "#7A4EAB",
}

# Landsat / Sentinel-2 platform chains (adjacent platforms overlap in time)
PLATFORM_CHAINS = {
    "Landsat": ["landsat-5", "landsat-7", "landsat-8", "landsat-9"],
    "Sentinel-2": ["sentinel-2a", "sentinel-2b", "sentinel-2c"],
}


# ====================================================================================================
# CONFIGURATION
# ====================================================================================================

@dataclass
class CleaningConfig:
    """All clean-up settings (saved with the outputs)."""

    # ---------------- Value filter ----------------
    reference_index: str = "NDVI"           # index used for the scene-level decisions
    value_column: str = "Mean"              # scene statistic tested
    low_value_threshold: Optional[float] = 0.10   # scene value below this = missed cloud / water; None = off
    outlier_window_days: int = 120          # neighbours within ± this many days
    outlier_z: float = 3.5                  # robust z below -this = outlier (drops only)
    outlier_min_neighbours: int = 6         # fewer neighbours -> no test for that scene
    min_robust_sd: float = 0.01             # floor on the robust SD (avoids z blow-up in flat periods)

    # ---------------- Cross-site (regional) drop ----------------
    regional_drop: Optional[float] = 0.10   # median anomaly across sites below -this = cloud / haze / smoke; None = off
    regional_min_sites: int = 5             # sites that must have a kept scene on the date
    regional_window_days: int = 365         # each site's anomaly = value - its own median over ± this window
    regional_min_neighbours: int = 3        # fewer neighbours -> no anomaly for that scene

    # ---------------- Tide filter: modelled tide (FES2022, m MSL) ----------------
    tide_model_max_m_msl: Optional[float] = None   # scenes with Tide_Model_m_MSL above this removed; None = off
    tide_model_max_by_polygon: dict = field(default_factory=dict)   # {Poly_ID: level m MSL} overrides

    # ---------------- Tide filter: gauge record ----------------
    tide_csv: Optional[str] = None          # gauge record; None = no tide filter
    tide_utc_offset_h: float = 10.0         # gauge time zone (AEST = UTC+10, no DST in Queensland)
    tide_max_m_lat: Optional[float] = 1.84  # scenes above this level are removed (MHWN by default)
    tide_max_by_polygon: dict = field(default_factory=dict)   # {Poly_ID: level} overrides
    tide_max_gap_min: int = 20              # interpolation only between readings this close
    keep_no_tide_data: bool = True          # scenes outside the gauge record: keep (flagged) or drop

    # ---------------- Period outputs ----------------
    temporal_outputs: tuple = (("monthly", 1), ("monthly", 3))
    anchor: str = "calendar"
    year_start_month: int = 1
    min_scenes_confident: int = 2           # periods with fewer scenes are flagged Low_Confidence

    # ---------------- Platform step ----------------
    pair_max_days: int = 8                  # two platforms' scenes this close form a pair
    min_pairs: int = 10                     # fewer pairs -> offset not estimated
    apply_platform_offsets: bool = False    # True = shift platforms onto the reference platform
    reference_platform: Optional[str] = None   # default: landsat-8 / sentinel-2a
    offset_scope: str = "pooled"            # "pooled" = median over polygons (one offset per pair and
                                            # index, cannot absorb site change); "polygon" = per polygon

    def __post_init__(self):
        if self.reference_platform is not None and not isinstance(self.reference_platform, str):
            raise ValueError("reference_platform must be a platform name (e.g. 'landsat-8') or None.")
        if self.offset_scope not in ("pooled", "polygon"):
            raise ValueError("offset_scope must be 'pooled' or 'polygon'.")

    def to_json(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, default=str)


# ====================================================================================================
# INPUT
# ====================================================================================================

def find_scene_caches(output_folder: Union[str, Path], sensor_label: str) -> pd.DataFrame:
    """
    List the scene-statistics caches of one sensor.

    Args:
        output_folder (str | Path): ``OUTPUT`` folder of the time-series workflow.
        sensor_label (str): ``"Landsat"`` or ``"Sentinel-2"``.

    Returns:
        pd.DataFrame: ``Poly_ID``, ``Poly_Name``, ``Folder``, ``Path`` (one row per polygon).
    """
    root = Path(output_folder) / sensor_label
    rows = []
    for path in sorted(root.glob("*/*_Scene_Stats.csv")):
        folder = path.parent
        poly_id, _, poly_name = folder.name.partition("_")
        rows.append({"Poly_ID": poly_id, "Poly_Name": poly_name, "Folder": folder, "Path": path})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No *_Scene_Stats.csv found under {root}")
    df["_order"] = pd.to_numeric(df["Poly_ID"], errors="coerce")
    return df.sort_values(["_order", "Poly_ID"]).drop(columns="_order").reset_index(drop=True)


def read_scene_cache(path: Union[str, Path]) -> pd.DataFrame:
    """Read one ``*_Scene_Stats.csv`` with proper dtypes."""
    return normalise_scene_table(pd.read_csv(path, parse_dates=["Datetime_UTC"]))


def normalise_scene_table(df: pd.DataFrame) -> pd.DataFrame:
    """Scene table (from a cache file or from memory) with the dtypes the cleaning expects."""
    df = df.copy()
    df["Datetime_UTC"] = pd.to_datetime(df["Datetime_UTC"])
    df["Solar_Date"] = pd.to_datetime(df["Solar_Date"])
    if df["Passes_QA"].dtype != bool:
        df["Passes_QA"] = df["Passes_QA"].astype(str).str.lower().isin(["true", "1"])
    if "Platform" not in df:
        df["Platform"] = "unknown"
    df["Platform"] = df["Platform"].fillna("unknown")
    return df


def read_tide_record(path: Union[str, Path], utc_offset_h: float = 10.0) -> pd.Series:
    """
    Read a gauge record and return water level (m LAT) indexed by **UTC** time.

    Two layouts are recognised:
      * normalised (``DateTime``, ``Level_m_LAT``, optional ``Valid``) — from the tide-record notebook
      * raw (``datetime_AEST``, ``water_level_m_LAT``; day-first dates)

    Args:
        path (str | Path): CSV file.
        utc_offset_h (float, optional): Gauge time zone offset from UTC (AEST = 10).

    Returns:
        pd.Series: Level in m LAT, UTC index, sorted, invalid / missing readings removed.
    """
    head = pd.read_csv(path, nrows=0).columns
    if "Level_m_LAT" in head:
        df = pd.read_csv(path, usecols=[c for c in ("DateTime", "Level_m_LAT", "Valid") if c in head])
        t = pd.to_datetime(df["DateTime"])
        level = df["Level_m_LAT"]
        if "Valid" in df:
            ok = df["Valid"].astype(str).str.lower().isin(["true", "1"])
            level = level.where(ok)
    elif "water_level_m_LAT" in head:
        df = pd.read_csv(path)
        tcol = [c for c in df.columns if c.lower().startswith("datetime")][0]
        t = pd.to_datetime(df[tcol], dayfirst=True)
        level = df["water_level_m_LAT"]
    else:
        raise ValueError(f"Unrecognised gauge layout: {list(head)}")
    s = pd.Series(pd.to_numeric(level, errors="coerce").values,
                  index=t - pd.Timedelta(hours=utc_offset_h)).dropna().sort_index()
    s = s[~s.index.duplicated()]
    s.index.name = "Datetime_UTC"
    return s


def tide_at(times_utc, tide: pd.Series, max_gap_min: int = 20) -> np.ndarray:
    """
    Gauge level at each time, linearly interpolated between the two surrounding readings.

    Returns NaN outside the record, or when the surrounding readings are more than
    ``max_gap_min`` minutes apart (gauge gap).
    """
    t = pd.to_datetime(pd.Series(times_utc)).values.astype("datetime64[ns]").astype("int64")
    ti = tide.index.values.astype("datetime64[ns]").astype("int64")
    vi = tide.values.astype(float)
    n = len(ti)
    out = np.full(t.shape, np.nan)
    j = np.searchsorted(ti, t, side="left")              # first reading at or after t
    jc = np.clip(j, 0, n - 1)
    exact = (j < n) & (ti[jc] == t)
    out[exact] = vi[jc][exact]
    inner = ~exact & (j > 0) & (j < n)
    j0, j1 = np.clip(j - 1, 0, n - 1), jc
    span = (ti[j1] - ti[j0]).astype(float)
    inner &= (span > 0) & (span / 6e10 <= max_gap_min)
    w = np.where(span > 0, (t - ti[j0]) / np.where(span > 0, span, 1.0), 0.0)
    out[inner] = vi[j0][inner] + w[inner] * (vi[j1][inner] - vi[j0][inner])
    return out


# ====================================================================================================
# SCENE FLAGS
# ====================================================================================================

def robust_neighbour_z(dates: pd.Series, values: pd.Series, window_days: int, min_neighbours: int,
                       min_robust_sd: float) -> pd.DataFrame:
    """
    Robust z-score of each value against its neighbours within ± ``window_days`` (itself excluded).

    ``z = (x - median(neighbours)) / max(1.4826 * MAD(neighbours), min_robust_sd)``

    Returns:
        pd.DataFrame: ``Neighbour_Median``, ``Neighbour_Robust_SD``, ``N_Neighbours``, ``Robust_Z``
        aligned with the input order.
    """
    d = pd.to_datetime(dates).values.astype("datetime64[D]").astype("int64")
    v = values.to_numpy(dtype=float)
    order = np.argsort(d)
    ds, vs = d[order], v[order]
    med = np.full(len(v), np.nan); sd = np.full(len(v), np.nan)
    nn = np.zeros(len(v), dtype=int); z = np.full(len(v), np.nan)
    lo = np.searchsorted(ds, ds - window_days, side="left")
    hi = np.searchsorted(ds, ds + window_days, side="right")
    for k in range(len(ds)):
        nb = np.concatenate([vs[lo[k]:k], vs[k + 1:hi[k]]])
        nb = nb[np.isfinite(nb)]
        nn[k] = nb.size
        if nb.size >= min_neighbours and np.isfinite(vs[k]):
            m = np.median(nb)
            s = max(MAD_TO_SD * np.median(np.abs(nb - m)), min_robust_sd)
            med[k], sd[k], z[k] = m, s, (vs[k] - m) / s
    out = pd.DataFrame({"Neighbour_Median": np.nan, "Neighbour_Robust_SD": np.nan,
                        "N_Neighbours": 0, "Robust_Z": np.nan}, index=range(len(v)))
    out.loc[order, "Neighbour_Median"] = med
    out.loc[order, "Neighbour_Robust_SD"] = sd
    out.loc[order, "N_Neighbours"] = nn
    out.loc[order, "Robust_Z"] = z
    return out


def flag_scenes(scene_df: pd.DataFrame, ccfg: CleaningConfig, tide: Optional[pd.Series] = None,
                poly_id=None) -> pd.DataFrame:
    """
    Scene-level decisions for one polygon (one row per scene).

    Order: polygon QA → tide → low value → robust outlier (neighbours = scenes still kept).

    Returns:
        pd.DataFrame: ``Datetime_UTC``, ``Solar_Date``, ``Platform``, reference value,
        ``Tide_m_LAT``, ``Tide_Status``, ``Robust_Z`` …, ``Keep`` and ``Drop_Reason``.
    """
    ref = scene_df[scene_df["Index"] == ccfg.reference_index]
    if ref.empty:
        raise KeyError(f"Reference index {ccfg.reference_index} not in the scene table.")
    model_col = "Tide_Model_m_MSL"
    cols = ["Datetime_UTC", "Solar_Date", "Platform", "Passes_QA", "Valid_Fraction", ccfg.value_column]
    sc = ref[cols + ([model_col] if model_col in ref else [])].rename(
        columns={ccfg.value_column: "Ref_Value"}).reset_index(drop=True)
    reason = np.where(sc["Passes_QA"], "", "qa_fail").astype(object)

    # ---- tide ----
    sc["Tide_m_LAT"] = np.nan
    sc["Tide_Status"] = "not_checked"
    if ccfg.tide_model_max_m_msl is not None:
        if model_col not in sc:
            raise KeyError("tide_model_max_m_msl is set but the scene table has no Tide_Model_m_MSL; "
                           "run the tide modelling step first.")
        limit = ccfg.tide_model_max_by_polygon.get(str(poly_id), ccfg.tide_model_max_m_msl)
        lvl = sc[model_col].to_numpy(dtype=float)
        status = np.where(np.isnan(lvl), "no_tide_data", np.where(lvl > limit, "high_tide", "ok"))
        sc["Tide_Status"] = status
        sc["Tide_Limit_m_MSL"] = limit
        drop_tide = (status == "high_tide") | ((status == "no_tide_data") & (not ccfg.keep_no_tide_data))
        reason = np.where((reason == "") & drop_tide, "high_tide", reason)
    if tide is not None:
        limit = ccfg.tide_max_by_polygon.get(str(poly_id), ccfg.tide_max_m_lat)
        lvl = tide_at(sc["Datetime_UTC"], tide, ccfg.tide_max_gap_min)
        sc["Tide_m_LAT"] = lvl
        status = np.where(np.isnan(lvl), "no_tide_data",
                          np.where(lvl > (limit if limit is not None else np.inf), "high_tide", "ok"))
        sc["Tide_Status"] = status
        sc["Tide_Limit_m_LAT"] = limit
        drop_tide = (status == "high_tide") | ((status == "no_tide_data") & (not ccfg.keep_no_tide_data))
        reason = np.where((reason == "") & drop_tide, "high_tide", reason)

    # ---- absolute low value ----
    if ccfg.low_value_threshold is not None:
        low = sc["Ref_Value"] < ccfg.low_value_threshold
        reason = np.where((reason == "") & low, "low_value", reason)

    # ---- robust outlier among the scenes still kept ----
    cand = np.flatnonzero(reason == "")
    rz = robust_neighbour_z(sc.loc[cand, "Solar_Date"], sc.loc[cand, "Ref_Value"],
                            ccfg.outlier_window_days, ccfg.outlier_min_neighbours, ccfg.min_robust_sd)
    for col in rz.columns:
        sc[col] = np.nan
        sc.loc[cand, col] = rz[col].to_numpy()
    out = sc["Robust_Z"] < -ccfg.outlier_z
    reason = np.where((reason == "") & out, "outlier", reason)

    sc["Drop_Reason"] = np.where(reason == "", "kept", reason)
    sc["Keep"] = sc["Drop_Reason"] == "kept"
    return sc


def regional_drops(flags_by_poly: dict, ccfg: CleaningConfig) -> pd.DataFrame:
    """
    Cross-site test: dates on which most polygons drop together (cloud, haze, smoke), not one site.

    For every polygon, each scene that passed QA and tide gets an anomaly = value - median of that polygon's
    kept scenes within ± ``regional_window_days``. A date is flagged when at least
    ``regional_min_sites`` polygons have a kept scene on it and their median anomaly is below
    ``-regional_drop``. Real change at one site (e.g. dieback) does not move the median across sites,
    and a lasting regional change is absorbed by each site's centred window.

    Args:
        flags_by_poly (dict): ``{Poly_ID: flags}`` from :func:`flag_scenes`.
        ccfg (CleaningConfig): Clean-up settings.

    Returns:
        pd.DataFrame: One row per date seen by enough sites: ``Solar_Date``, ``Regional_N_Sites``,
        ``Regional_Median_Anomaly``, ``Regional_Drop`` (bool); plus per-scene anomalies are written
        into each flags table as ``Site_Anomaly``.
    """
    w = int(ccfg.regional_window_days)
    rows = []
    for pid, fl in flags_by_poly.items():
        fl["Site_Anomaly"] = np.nan
        reason = fl["Drop_Reason"].to_numpy()
        # every scene that passed polygon QA and tide counts as "seen" by the site (so a date the
        # low-value floor already removed at some sites still has all its sites), but the
        # baseline median uses only clean (kept) scenes
        seen = np.flatnonzero(np.isin(reason, ["kept", "low_value", "outlier"]))
        if seen.size == 0:
            continue
        d_all = pd.to_datetime(fl["Solar_Date"]).values.astype("datetime64[D]").astype("int64")
        v_all = fl["Ref_Value"].to_numpy(dtype=float)
        base = reason == "kept"
        bd, bv = d_all[base], v_all[base]
        order = np.argsort(bd)
        bd, bv = bd[order], bv[order]
        anom = np.full(seen.size, np.nan)
        for j, r in enumerate(seen):
            lo = np.searchsorted(bd, d_all[r] - w, side="left")
            hi = np.searchsorted(bd, d_all[r] + w, side="right")
            nb = bv[lo:hi]
            if base[r]:                       # leave the scene itself out of its own baseline
                nb = np.delete(nb, np.flatnonzero((bd[lo:hi] == d_all[r]) & (nb == v_all[r]))[:1])
            nb = nb[np.isfinite(nb)]
            if nb.size >= ccfg.regional_min_neighbours:
                anom[j] = v_all[r] - np.median(nb)
        fl.loc[fl.index[seen], "Site_Anomaly"] = anom
        rows.append(pd.DataFrame({"Solar_Date": pd.to_datetime(fl["Solar_Date"].iloc[seen]).values,
                                  "Poly_ID": pid, "Site_Anomaly": anom}))
    if not rows:
        return pd.DataFrame(columns=["Solar_Date", "Regional_N_Sites", "Regional_Median_Anomaly", "Regional_Drop"])
    allr = pd.concat(rows, ignore_index=True).dropna(subset=["Site_Anomaly"])
    g = allr.groupby("Solar_Date")["Site_Anomaly"].agg(Regional_N_Sites="count",
                                                         Regional_Median_Anomaly="median").reset_index()
    g["Regional_Drop"] = ((g["Regional_N_Sites"] >= ccfg.regional_min_sites)
                          & (g["Regional_Median_Anomaly"] < -float(ccfg.regional_drop)))
    return g


def apply_scene_flags(scene_df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Attach the scene decisions to every index row of the scene table."""
    cols = ["Datetime_UTC", "Tide_m_LAT", "Tide_Status", "Robust_Z", "N_Neighbours", "Keep", "Drop_Reason"]
    cols += [c for c in ("Site_Anomaly", "Regional_Median_Anomaly", "Regional_N_Sites") if c in flags]
    out = scene_df.merge(flags[cols], on="Datetime_UTC", how="left")
    out["Keep"] = out["Keep"].fillna(False).astype(bool)
    out["Drop_Reason"] = out["Drop_Reason"].fillna("qa_fail")
    return out


# ====================================================================================================
# PLATFORM STEP
# ====================================================================================================

def _signed_rank_p(diff: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value (normal approximation, ties averaged)."""
    d = diff[np.isfinite(diff) & (diff != 0)]
    n = d.size
    if n < 6:
        return np.nan
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    w = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (counts ** 3 - counts).sum() / 48.0
    z = (w - mu) / math.sqrt(var) if var > 0 else 0.0
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def platform_pairs(clean_df: pd.DataFrame, index: str, platform_a: str, platform_b: str,
                   max_days: int = 8, value_column: str = "Mean") -> pd.DataFrame:
    """
    Near-coincident kept scenes of two platforms (each A scene paired with its nearest B scene).

    Returns:
        pd.DataFrame: ``Date_A``, ``Date_B``, ``Gap_Days``, ``Value_A``, ``Value_B``, ``Diff_B_minus_A``.
    """
    d = clean_df[(clean_df["Index"] == index) & clean_df["Keep"]]
    a = d[d["Platform"] == platform_a].sort_values("Solar_Date")
    b = d[d["Platform"] == platform_b].sort_values("Solar_Date")
    if a.empty or b.empty:
        return pd.DataFrame()
    m = pd.merge_asof(a[["Solar_Date", value_column]].rename(columns={value_column: "Value_A"}),
                      b[["Solar_Date", value_column]].rename(columns={"Solar_Date": "Date_B", value_column: "Value_B"}),
                      left_on="Solar_Date", right_on="Date_B", direction="nearest",
                      tolerance=pd.Timedelta(days=max_days))
    m = m.dropna(subset=["Value_B"]).rename(columns={"Solar_Date": "Date_A"})
    m["Gap_Days"] = (m["Date_B"] - m["Date_A"]).dt.days.abs()
    m["Diff_B_minus_A"] = m["Value_B"] - m["Value_A"]
    return m.reset_index(drop=True)


def platform_offsets(clean_df: pd.DataFrame, indices, sensor_label: str, ccfg: CleaningConfig,
                     poly_id=None) -> pd.DataFrame:
    """
    Paired-difference summary for every adjacent platform pair and index.

    Returns:
        pd.DataFrame: one row per (index, pair) with ``N_Pairs``, ``Median_Diff``, ``Robust_SD``,
        ``Mean_Diff``, ``P_Signed_Rank``, overlap dates and the ``Offset_Estimated`` flag.
    """
    chain = PLATFORM_CHAINS.get(sensor_label, [])
    rows = []
    for idx in indices:
        for a, b in zip(chain[:-1], chain[1:]):
            pr = platform_pairs(clean_df, idx, a, b, ccfg.pair_max_days, ccfg.value_column)
            n = len(pr)
            diff = pr["Diff_B_minus_A"].to_numpy() if n else np.array([])
            med = float(np.median(diff)) if n else np.nan
            rows.append({
                "Poly_ID": poly_id, "Index": idx, "Platform_A": a, "Platform_B": b, "N_Pairs": n,
                "First_Pair": pr["Date_A"].min() if n else None, "Last_Pair": pr["Date_A"].max() if n else None,
                "Median_Diff": med,
                "Robust_SD": float(MAD_TO_SD * np.median(np.abs(diff - med))) if n else np.nan,
                "Mean_Diff": float(np.mean(diff)) if n else np.nan,
                "P_Signed_Rank": _signed_rank_p(diff) if n else np.nan,
                "Offset_Estimated": n >= ccfg.min_pairs,
            })
    return pd.DataFrame(rows)


def pooled_offsets(offsets: pd.DataFrame, min_pairs: int = 10) -> pd.DataFrame:
    """
    One offset per index and platform pair: the median of the per-polygon median differences.

    A pooled offset is a property of the two sensors, so it cannot absorb a real change at one
    site during the overlap (which a per-polygon offset can).

    Returns:
        pd.DataFrame: ``Index``, ``Platform_A``, ``Platform_B``, ``N_Polygons``, ``N_Pairs``,
        ``Median_Diff``, ``Polygon_Spread`` (MAD x 1.4826 of the polygon medians), ``Offset_Estimated``.
    """
    est = offsets[offsets["Offset_Estimated"]]
    rows = []
    for (idx, a, b), sub in offsets.groupby(["Index", "Platform_A", "Platform_B"], sort=False):
        e = est[(est["Index"] == idx) & (est["Platform_A"] == a) & (est["Platform_B"] == b)]
        med = float(e["Median_Diff"].median()) if len(e) else np.nan
        rows.append({
            "Index": idx, "Platform_A": a, "Platform_B": b, "N_Polygons": len(e),
            "N_Pairs": int(sub["N_Pairs"].sum()), "Median_Diff": med,
            "Polygon_Spread": float(MAD_TO_SD * np.median(np.abs(e["Median_Diff"] - med))) if len(e) else np.nan,
            "Offset_Estimated": bool(len(e)) and int(sub["N_Pairs"].sum()) >= min_pairs,
        })
    return pd.DataFrame(rows)


def clean_scene_tables(raw_by_poly: dict, ccfg: CleaningConfig, sensor_label: str,
                       tide: Optional[pd.Series] = None, verbose: bool = True) -> dict:
    """
    Flag and (optionally) harmonise the scene tables of every polygon of one sensor.

    Shared by the time-series notebook (tables in memory) and :func:`clean_sensor` (cache files).
    Platform offsets are estimated per polygon from the kept scenes; with ``offset_scope="pooled"``
    the median over polygons is applied to every polygon.

    Args:
        raw_by_poly (dict): ``{Poly_ID: scene table}`` (output of ``scene_stats_to_frame`` or a cache).
        ccfg (CleaningConfig): Clean-up settings.
        sensor_label (str): ``"Landsat"`` or ``"Sentinel-2"``.
        tide (pd.Series, optional): Gauge level indexed by UTC time.
        verbose (bool, optional): Print one line per polygon.

    Returns:
        dict: ``scenes`` ({Poly_ID: clean table, ``Passes_Polygon_QA`` = p200 QA, ``Keep`` =
        final decision}), ``flags`` ({Poly_ID: one row per scene}), ``offsets`` (per polygon),
        ``offsets_applied`` (the table actually applied) and ``summary``.
    """
    flagged, flags_all, offsets_all, summary = {}, {}, [], []
    raws = {pid: normalise_scene_table(r) for pid, r in raw_by_poly.items() if r is not None and len(r)}

    # ---- pass 1: per-site decisions (QA, tide, low value, outlier) ----
    for pid, raw in raws.items():
        flags_all[pid] = flag_scenes(raw, ccfg, tide, poly_id=pid)

    # ---- pass 2: cross-site drop (same date, most sites) ----
    regional = pd.DataFrame()
    if ccfg.regional_drop is not None and len(flags_all) >= ccfg.regional_min_sites:
        regional = regional_drops(flags_all, ccfg)
        hit = set(pd.to_datetime(regional.loc[regional["Regional_Drop"], "Solar_Date"]))
        info = regional.set_index("Solar_Date")
        for pid, fl in flags_all.items():
            sd = pd.to_datetime(fl["Solar_Date"])
            fl["Regional_Median_Anomaly"] = sd.map(info["Regional_Median_Anomaly"])
            fl["Regional_N_Sites"] = sd.map(info["Regional_N_Sites"])
            drop = sd.isin(hit) & (fl["Drop_Reason"] == "kept")
            fl.loc[drop, "Drop_Reason"] = "regional_drop"
            fl["Keep"] = fl["Drop_Reason"] == "kept"
        if verbose:
            print(f"🛰️ {sensor_label}: {len(hit)} date(s) dropped at most sites together "
                  f"(≥ {ccfg.regional_min_sites} sites, median anomaly < −{ccfg.regional_drop}): "
                  f"{', '.join(sorted(str(d.date()) for d in hit)) or 'none'}")

    # ---- pass 3: attach decisions, platform offsets ----
    for pid, raw in raws.items():
        flags = flags_all[pid]
        clean = apply_scene_flags(raw, flags)
        clean["Passes_Polygon_QA"] = clean["Passes_QA"]
        offs = platform_offsets(clean, list(dict.fromkeys(clean["Index"])), sensor_label, ccfg, poly_id=pid)
        flagged[pid] = clean
        offsets_all.append(offs)

        counts = flags["Drop_Reason"].value_counts()
        summary.append({
            "Sensor": sensor_label, "Poly_ID": pid, "Scenes": len(flags),
            "QA_Fail": int(counts.get("qa_fail", 0)), "High_Tide": int(counts.get("high_tide", 0)),
            "Low_Value": int(counts.get("low_value", 0)), "Outlier": int(counts.get("outlier", 0)),
            "Regional_Drop": int(counts.get("regional_drop", 0)),
            "Kept": int(counts.get("kept", 0)),
            "No_Tide_Data_Kept": int(((flags["Tide_Status"] == "no_tide_data") & flags["Keep"]).sum()),
        })
        if verbose:
            s = summary[-1]
            print(f"🧹 {sensor_label} | {pid}: kept {s['Kept']}/{s['Scenes']} (QA {s['QA_Fail']}, "
                  f"tide {s['High_Tide']}, low {s['Low_Value']}, outlier {s['Outlier']}, "
                  f"regional {s['Regional_Drop']})")

    offsets = pd.concat(offsets_all, ignore_index=True) if offsets_all else pd.DataFrame()
    applied = pd.DataFrame()
    if ccfg.apply_platform_offsets and not offsets.empty:
        applied = pooled_offsets(offsets, ccfg.min_pairs) if ccfg.offset_scope == "pooled" else offsets
    scenes = {}
    for pid, clean in flagged.items():
        if not applied.empty:
            use = applied if ccfg.offset_scope == "pooled" else applied[applied["Poly_ID"] == pid]
            clean = harmonise_platforms(clean, use, sensor_label, ccfg)
        else:
            clean["Platform_Offset"] = 0.0
        clean["Passes_QA"] = clean["Keep"]          # downstream aggregation and plots use Passes_QA
        scenes[pid] = clean
    return {"scenes": scenes, "flags": flags_all, "regional": regional, "offsets": offsets, "offsets_applied": applied,
            "summary": pd.DataFrame(summary)}


def harmonise_platforms(clean_df: pd.DataFrame, offsets: pd.DataFrame, sensor_label: str,
                        ccfg: CleaningConfig) -> pd.DataFrame:
    """
    Shift each platform onto the reference platform by chaining adjacent median offsets.

    For the chain L5 → L7 → L8 → L9 with reference L8: L7 += d(L7→L8), L5 += d(L5→L7) + d(L7→L8),
    L9 -= d(L8→L9). Mixed-platform days (``a+b``) and platforms without an estimate are left as is.
    The applied offset is stored in ``Platform_Offset``.
    """
    chain = PLATFORM_CHAINS.get(sensor_label, [])
    ref = ccfg.reference_platform or {"Landsat": "landsat-8", "Sentinel-2": "sentinel-2a"}.get(sensor_label)
    out = clean_df.copy()
    out["Platform_Offset"] = 0.0
    if ref not in chain:
        raise ValueError(f"Reference platform '{ref}' is not in the {sensor_label} chain {chain}.")
    r = chain.index(ref)
    for idx, sub in offsets.groupby("Index"):
        step = {(row.Platform_A, row.Platform_B): (row.Median_Diff if row.Offset_Estimated else np.nan)
                for row in sub.itertuples()}
        for i, plat in enumerate(chain):
            if plat == ref:
                continue
            if i < r:
                parts = [step.get((chain[k], chain[k + 1]), np.nan) for k in range(i, r)]
                off = float(np.sum(parts))
            else:
                parts = [step.get((chain[k], chain[k + 1]), np.nan) for k in range(r, i)]
                off = -float(np.sum(parts))
            if not np.isfinite(off):
                continue
            m = (out["Index"] == idx) & (out["Platform"] == plat)
            out.loc[m, STAT_COLUMNS] = out.loc[m, STAT_COLUMNS] + off
            out.loc[m, "Platform_Offset"] = off
    return out


# ====================================================================================================
# PERIOD OUTPUTS
# ====================================================================================================

def centred_3month(clean_df: pd.DataFrame, value_column: str = "Mean") -> pd.DataFrame:
    """
    Centred 3-month value for every month: mean of the kept scene values in months m-1, m, m+1.

    Returns:
        pd.DataFrame: ``Index``, ``Period_Start`` (month), ``C3M_N_Scenes``, ``C3M_Scene_Mean``.
    """
    d = clean_df[clean_df["Keep"]].copy()
    if d.empty:
        return pd.DataFrame(columns=["Index", "Period_Start", "C3M_N_Scenes", "C3M_Scene_Mean"])
    d["m"] = d["Solar_Date"].dt.year * 12 + d["Solar_Date"].dt.month - 1
    out = []
    for idx, sub in d.groupby("Index"):
        g = sub.groupby("m")[value_column].agg(["sum", "count"])
        full = np.arange(g.index.min() - 1, g.index.max() + 2)
        g = g.reindex(full, fill_value=0)
        s3 = g["sum"].rolling(3, center=True, min_periods=1).sum()
        n3 = g["count"].rolling(3, center=True, min_periods=1).sum()
        months = pd.to_datetime({"year": full // 12, "month": full % 12 + 1, "day": 1})
        out.append(pd.DataFrame({"Index": idx, "Period_Start": months.dt.date.values,
                                 "C3M_N_Scenes": n3.astype(int).values,
                                 "C3M_Scene_Mean": np.where(n3 > 0, s3 / n3.replace(0, np.nan), np.nan)}))
    return pd.concat(out, ignore_index=True)


def clean_period_tables(clean_df: pd.DataFrame, ccfg: CleaningConfig, time_range: tuple) -> dict:
    """
    Aggregate the kept scenes to every requested step, with confidence flags.

    Monthly-1 tables also get the centred 3-month value (``C3M_*``).

    Returns:
        dict: ``{step_label: DataFrame}``.
    """
    base = clean_df.copy()
    base["Passes_QA"] = base["Keep"]
    base["Solar_Date"] = base["Solar_Date"].dt.date
    tables = {}
    c3 = centred_3month(clean_df, ccfg.value_column)
    for step, n in ccfg.temporal_outputs:
        lab = step_label(step, n)
        agg = aggregate_scene_stats(base, step, n=n, anchor=ccfg.anchor,
                                    year_start_month=ccfg.year_start_month, time_range=time_range,
                                    min_scenes=1, qa_only=True)
        if step == "daily":
            tables[lab] = agg
            continue
        agg["Single_Scene"] = agg["N_Scenes"] == 1
        agg["Low_Confidence"] = agg["N_Scenes"] < ccfg.min_scenes_confident
        if step == "monthly" and n == 1:
            agg = agg.merge(c3, on=["Index", "Period_Start"], how="left")
            agg["C3M_N_Scenes"] = agg["C3M_N_Scenes"].fillna(0).astype(int)
        tables[lab] = agg
    return tables


# ====================================================================================================
# PIPELINE
# ====================================================================================================

def clean_sensor(output_folder: Union[str, Path], sensor_label: str, ccfg: CleaningConfig,
                 time_range: tuple, poly_types: Optional[dict] = None, verbose: bool = True) -> dict:
    """
    Clean every polygon cache of one sensor and write the cleaned outputs.

    Written (``OUTPUT/<Sensor>/``):
      * ``<ID>_<Name>/clean/<stem>_Scene_Stats_Clean.csv`` — every scene × index with decisions
      * ``<ID>_<Name>/clean/per_index/<stem>_<INDEX>_<Step>_Clean.csv``
      * ``All_Polygons_<Sensor>_<Step>_Clean.csv``
      * ``Cleaning_Summary_<Sensor>.csv`` · ``Platform_Offsets_<Sensor>.csv`` · ``Cleaning_Config_<Sensor>.json``

    Returns:
        dict: ``summary``, ``offsets``, ``scenes`` ({Poly_ID: clean table}), ``periods`` ({step: table}).
    """
    root = Path(output_folder) / sensor_label
    caches = find_scene_caches(output_folder, sensor_label)
    tide = read_tide_record(ccfg.tide_csv, ccfg.tide_utc_offset_h) if ccfg.tide_csv else None
    if verbose and tide is not None:
        print(f"🌊 Tide record: {tide.index.min():%Y-%m-%d} → {tide.index.max():%Y-%m-%d} (UTC), "
              f"{len(tide):,} readings")
    poly_types = poly_types or {}
    periods = {}
    core = clean_scene_tables({c.Poly_ID: read_scene_cache(c.Path) for c in caches.itertuples()},
                              ccfg, sensor_label, tide, verbose=False)
    names = dict(zip(caches["Poly_ID"], caches["Poly_Name"]))
    offsets = core["offsets"]
    if not offsets.empty:
        offsets.insert(1, "Poly_Name", offsets["Poly_ID"].map(names))
    summary_rows = core["summary"].to_dict("records")

    for c, s in zip(caches.itertuples(), summary_rows):
        clean, flags = core["scenes"][c.Poly_ID], core["flags"][c.Poly_ID]

        stem = c.Path.stem.replace("_Scene_Stats", "")
        cdir = c.Folder / "clean"
        cdir.mkdir(parents=True, exist_ok=True)
        clean_out = clean.copy()
        clean_out["Solar_Date"] = clean_out["Solar_Date"].dt.date
        clean_out.to_csv(cdir / f"{stem}_Scene_Stats_Clean.csv", index=False)

        tables = clean_period_tables(clean, ccfg, time_range)
        for lab, tab in tables.items():
            tab.insert(0, "Sensor", sensor_label)
            tab.insert(0, "Poly_Type", poly_types.get(str(c.Poly_ID), ""))
            tab.insert(0, "Poly_Name", c.Poly_Name)
            tab.insert(0, "Poly_ID", c.Poly_ID)
            pdir = cdir / "per_index"
            pdir.mkdir(exist_ok=True)
            for idx, sub in tab.groupby("Index", sort=False):
                sub.drop(columns="Index").to_csv(pdir / f"{stem}_{idx}_{lab}_Clean.csv", index=False)
            periods.setdefault(lab, []).append(tab)

        mon = tables.get("Monthly_1")
        ref_mon = mon[(mon["Index"] == ccfg.reference_index) & (mon["N_Scenes"] > 0)] if mon is not None else None
        s["Poly_Name"] = c.Poly_Name
        s["Months_With_Data"] = int(len(ref_mon)) if ref_mon is not None else None
        s["Single_Scene_Months_Pct"] = (round(100 * ref_mon["Single_Scene"].mean(), 1)
                                        if ref_mon is not None and len(ref_mon) else None)
        if verbose:
            print(f"🧹 {c.Poly_ID} {c.Poly_Name}: kept {s['Kept']}/{s['Scenes']} "
                  f"(QA {s['QA_Fail']}, tide {s['High_Tide']}, low {s['Low_Value']}, outlier {s['Outlier']}); "
                  f"single-scene months {s['Single_Scene_Months_Pct']}%")

    scenes = core["scenes"]
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(root / f"Cleaning_Summary_{sensor_label}.csv", index=False)
    offsets.to_csv(root / f"Platform_Offsets_{sensor_label}.csv", index=False)
    if not core["offsets_applied"].empty:
        core["offsets_applied"].to_csv(root / f"Platform_Offsets_Applied_{sensor_label}.csv", index=False)
    ccfg.to_json(root / f"Cleaning_Config_{sensor_label}.json")
    for lab, tabs in periods.items():
        all_df = pd.concat(tabs, ignore_index=True)
        all_df.to_csv(root / f"All_Polygons_{sensor_label}_{lab}_Clean.csv", index=False)
        periods[lab] = all_df
    return {"summary": summary, "offsets": offsets, "offsets_applied": core["offsets_applied"],
            "scenes": scenes, "periods": periods}


# ====================================================================================================
# FIGURES
# ====================================================================================================

def plot_cleaning(clean_df: pd.DataFrame, index: str, title: str = "", monthly: Optional[pd.DataFrame] = None,
                  value_column: str = "Mean", save_path=None, show=True):
    """
    Scene values coloured by decision (kept / QA fail / high tide / low value / outlier),
    with the cleaned monthly mean and centred 3-month line.
    """
    d = clean_df[clean_df["Index"] == index]
    fig, ax = plt.subplots(figsize=(14, 5))
    for reason in ["qa_fail", "high_tide", "low_value", "outlier", "regional_drop", "kept"]:
        s = d[d["Drop_Reason"] == reason]
        if s.empty:
            continue
        ax.plot(s["Solar_Date"], s[value_column], "o" if reason == "kept" else "x",
                ms=3 if reason == "kept" else 4, color=DROP_COLOURS[reason],
                alpha=0.5 if reason == "qa_fail" else 0.9, label=f"{reason} ({len(s)})")
    if monthly is not None and len(monthly):
        m = monthly[monthly["Index"] == index].sort_values("Period_Start")
        x = pd.to_datetime(m["Period_Start"]) + pd.Timedelta(days=15)
        if "C3M_Scene_Mean" in m:
            ax.plot(x, m["C3M_Scene_Mean"], "-", color="#2E2E2E", lw=1.2, label="centred 3-month mean")
        single = m[m["Single_Scene"]]
        ax.plot(pd.to_datetime(single["Period_Start"]) + pd.Timedelta(days=15), single["Scene_Mean_Mean"],
                "s", mfc="none", mec="#7A4EAB", ms=6, label=f"single-scene months ({len(single)})")
    ax.set_ylabel(f"{index} scene {value_column.lower()}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=4, loc="lower left")
    ax.set_title(title)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show() if show else plt.close(fig)


def plot_platform_pairs(clean_df: pd.DataFrame, index: str, sensor_label: str, max_days: int = 8,
                        value_column: str = "Mean", title: str = "", save_path=None, show=True):
    """Paired differences (later minus earlier platform) through time for every adjacent pair."""
    chain = PLATFORM_CHAINS.get(sensor_label, [])
    fig, ax = plt.subplots(figsize=(14, 4))
    colours = ["#005581", "#D9822B", "#1ABDC9", "#7A4EAB"]
    for k, (a, b) in enumerate(zip(chain[:-1], chain[1:])):
        pr = platform_pairs(clean_df, index, a, b, max_days, value_column)
        if pr.empty:
            continue
        med = pr["Diff_B_minus_A"].median()
        ax.plot(pr["Date_A"], pr["Diff_B_minus_A"], "o", ms=3, color=colours[k % 4],
                label=f"{b} − {a}: median {med:+.3f} (n={len(pr)})")
        ax.hlines(med, pr["Date_A"].min(), pr["Date_A"].max(), color=colours[k % 4], lw=1.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel(f"Δ {index} ({value_column.lower()})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show() if show else plt.close(fig)
