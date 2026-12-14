"""
Band Index Polygon Statistics & Temporal Aggregation

Turns a cloud-masked reflectance cube into per-polygon, per-index statistics and
aggregates them to daily (per scene), n-monthly and n-yearly time steps.

Key Features:
- Reflectance scaling (DEA ARD int16 x 1e-4 -> 0-1) with optional masking of negative
  reflectance (terrain/cloud shadow artefacts) before any index is formed.
- Only pixels inside the polygon are kept (stacked to a 1-D `pixel` dimension) before
  any statistic is computed, so medians/percentiles are cheap and memory-safe.
- Per-scene statistics: mean, median, std (ddof = 0), min, max, percentiles, valid and
  total pixel counts, valid fraction and a QA pass flag.
- Period aggregation with explicit bin anchoring (calendar / start of range, optional
  water or financial year start) and two families of period statistics:
    * Scene_*  : statistics of the per-scene polygon means (each scene weighted equally)
    * Pooled_* : exact pixel-pooled mean and std over every valid pixel observation in the
                 period, recovered from the per-scene counts, means and std (no re-load).
- Tidy (long) and per-index CSV exports.

Author: Julian Manning
Created: October 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
from pathlib import Path
from typing import Iterable, Optional, Union

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd
import xarray as xr

# ---------------- Local ----------------
from band_index_catalogue_utility import FC_BANDS, INDEX_CATALOGUE, index_source, sensor_band_map, spyndex_params


# ====================================================================================================
# CONSTANTS
# ====================================================================================================

DEA_REFLECTANCE_SCALE = 1e-4   # DEA ARD surface reflectance is stored as int16 x 10 000

SCENE_STAT_COLUMNS = ["Mean", "Median", "Std", "Min", "Max"]

TEMPORAL_STEPS = ("daily", "monthly", "yearly")


# ====================================================================================================
# REFLECTANCE & INDICES
# ====================================================================================================

def prepare_reflectance(
    ds: xr.Dataset,
    sensor: str,
    s2_nir: str = "broad",
    scale: float = DEA_REFLECTANCE_SCALE,
    mask_negative: bool = True,
    band_map: Optional[dict] = None,
) -> xr.Dataset:
    """
    Rename DEA measurements to generic band names and scale to 0-1 reflectance.

    Args:
        ds (xr.Dataset): Cloud-masked dataset from ``load_ard`` (NaN where masked).
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        s2_nir (str, optional): Sentinel-2 NIR choice, must match what was loaded.
        scale (float, optional): Multiplier applied to every band. Defaults to 1e-4.
        mask_negative (bool, optional): Set a pixel to NaN in *every* band when any loaded band
            is negative (shadow / correction artefacts that make ratio indices explode).
            Defaults to True.
        band_map (dict, optional): Output name -> DEA measurement name, used instead of the
            sensor's generic map (the band export passes ``{label: dea_name}``).

    Fractional-cover variables (``fc_pv``, ``fc_npv``, ``fc_bs``, percent) added by ``load_sensor_block``
    are carried through unscaled and set to NaN wherever the reflectance is masked (cloud, shadow,
    negative reflectance), so they share the ARD cloud mask.

    Returns:
        xr.Dataset: float32 reflectance with generic band names (only the bands present), plus any FC variables.
    """
    band_map = band_map or sensor_band_map(sensor, s2_nir=s2_nir)
    # built per output name, so one measurement can feed two names (s2_nir="narrow": nir and nir_2 = B8A)
    out = xr.Dataset({name: ds[dea] for name, dea in band_map.items() if dea in ds.data_vars},
                     attrs=ds.attrs).astype("float32") * np.float32(scale)
    if mask_negative and len(out.data_vars):
        any_negative = None
        for var in out.data_vars:
            neg = out[var] < 0
            any_negative = neg if any_negative is None else (any_negative | neg)
        out = out.where(~any_negative)
    fc_names = [n for n in FC_BANDS if n in ds.data_vars]
    if fc_names and len(out.data_vars):
        clear = None
        for var in out.data_vars:
            ok = out[var].notnull()
            clear = ok if clear is None else (clear & ok)
        for n in fc_names:
            out[n] = ds[n].astype("float32").where(clear)
    return out


def compute_indices(refl: xr.Dataset, indices: Iterable[str]) -> xr.Dataset:
    """
    Compute band indices from generic-name reflectance.

    Catalogue indices use their own formula; any other name is computed with
    ``spyndex.computeIndex`` (spyndex default constants, e.g. L = 1 for SAVI-type indices).
    Infinite values (zero denominators) are converted to NaN so they never enter statistics.

    Args:
        refl (xr.Dataset): Output of :func:`prepare_reflectance`.
        indices (Iterable[str]): Index names from ``INDEX_CATALOGUE`` or ``spyndex.indices``.

    Returns:
        xr.Dataset: One float32 variable per index.
    """
    out = {}
    for idx in indices:
        custom = index_source(idx) == "custom"
        if custom:
            needed = INDEX_CATALOGUE[idx]["bands"]
        else:
            bands, constants, unsupported = spyndex_params(idx)
            if unsupported:
                raise KeyError(f"{idx} needs {unsupported}, which DEA ARD reflectance does not provide.")
            needed = list(bands.values())
        missing = [b for b in needed if b not in refl.data_vars]
        if missing:
            raise KeyError(f"{idx} needs bands {missing}, which were not loaded.")
        if custom:
            da = INDEX_CATALOGUE[idx]["func"](refl)
        else:
            import spyndex
            params = {code: refl[band] for code, band in bands.items()}
            da = spyndex.computeIndex(idx, params={**params, **constants})
        da = da.astype("float32")
        out[idx] = da.where(np.isfinite(da))
    return xr.Dataset(out, attrs=refl.attrs)


# ====================================================================================================
# POLYGON PIXEL SELECTION & PER-SCENE STATISTICS
# ====================================================================================================

def select_polygon_pixels(ds: xr.Dataset, mask: xr.DataArray) -> xr.Dataset:
    """
    Keep only the pixels inside the polygon, as a 1-D ``pixel`` dimension.

    Args:
        ds (xr.Dataset): Dataset with ``y`` and ``x`` dimensions (any extra dims, e.g. ``time``).
        mask (xr.DataArray): Boolean/0-1 polygon mask on the same ``y``/``x`` grid.

    Returns:
        xr.Dataset: Dataset with dims ``(..., pixel)``; ``n_total`` attribute = pixels in polygon.
    """
    mask_values = np.asarray(mask.values).astype(bool)
    if mask_values.shape != (ds.sizes["y"], ds.sizes["x"]):
        raise ValueError("Polygon mask grid does not match the dataset grid.")
    flat_idx = np.flatnonzero(mask_values.ravel())
    if flat_idx.size == 0:
        raise ValueError("Polygon mask is empty on this grid (polygon smaller than a pixel?). "
                         "Try ALL_TOUCHED = True or a finer resolution.")
    stacked = ds.stack(pixel=("y", "x")).isel(pixel=flat_idx)
    stacked = stacked.drop_vars(["pixel", "y", "x"], errors="ignore")
    if stacked.chunks:
        stacked = stacked.chunk({"pixel": -1})
    stacked.attrs["n_total"] = int(flat_idx.size)
    return stacked


def scene_statistics(
    pixels: xr.Dataset,
    percentiles: Iterable[float] = (10, 90),
) -> xr.Dataset:
    """
    Per-scene polygon statistics for every index (lazy if the input is dask-backed).

    Std uses ddof = 0 so that pixel-pooled statistics can be recovered exactly later.

    Args:
        pixels (xr.Dataset): Output of :func:`select_polygon_pixels` (dims ``time, pixel``).
        percentiles (Iterable[float], optional): Percentiles (0-100). Defaults to (10, 90).

    Returns:
        xr.Dataset: Variables named ``<INDEX>__<Stat>`` with dim ``time``.
    """
    out = {}
    pct = [float(p) for p in percentiles]
    for idx in pixels.data_vars:
        da = pixels[idx]
        out[f"{idx}__N_Valid"] = da.notnull().sum("pixel")
        out[f"{idx}__Mean"] = da.mean("pixel", skipna=True)
        out[f"{idx}__Median"] = da.median("pixel", skipna=True)
        out[f"{idx}__Std"] = da.std("pixel", skipna=True, ddof=0)
        out[f"{idx}__Min"] = da.min("pixel", skipna=True)
        out[f"{idx}__Max"] = da.max("pixel", skipna=True)
        if pct:
            q = da.quantile([p / 100.0 for p in pct], dim="pixel", skipna=True)
            for p in pct:
                out[f"{idx}__P{_pct_label(p)}"] = q.sel(quantile=p / 100.0).drop_vars("quantile")
    stats = xr.Dataset(out)
    stats.attrs["n_total"] = pixels.attrs.get("n_total")
    return stats


def _pct_label(p: float) -> str:
    return str(int(p)) if float(p).is_integer() else str(p).replace(".", "p")


def solar_date(times, longitude: float) -> pd.Series:
    """
    Approximate local solar date from UTC acquisition times and a longitude.

    Args:
        times (array-like): UTC timestamps.
        longitude (float): Longitude (degrees east) of the polygon centroid.

    Returns:
        pd.Series: Local solar calendar date (``datetime64[ns]`` at midnight).
    """
    t = pd.to_datetime(pd.Series(np.asarray(times)))
    return (t + pd.to_timedelta(longitude / 15.0, unit="h")).dt.normalize()


def scene_stats_to_frame(
    stats: xr.Dataset,
    longitude: float,
    min_valid_fraction: float = 0.5,
    min_valid_pixels: int = 1,
    platforms: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Convert computed per-scene statistics to a tidy table (one row per scene x index).

    Args:
        stats (xr.Dataset): *Computed* output of :func:`scene_statistics`.
        longitude (float): Polygon centroid longitude, used for the solar date.
        min_valid_fraction (float, optional): QA threshold on valid pixels / polygon pixels.
        min_valid_pixels (int, optional): QA threshold on the number of valid pixels.
        platforms (pd.Series, optional): Platform label indexed by solar date (see
            ``platform_lookup`` in the helper utility).

    Returns:
        pd.DataFrame: Columns ``Datetime_UTC, Solar_Date, [Platform], Index, N_Valid, N_Total,
        Valid_Fraction, Mean, Median, Std, Min, Max, P.., Passes_QA``.
    """
    n_total = int(stats.attrs["n_total"])
    df = stats.to_dataframe().reset_index()
    df = df.rename(columns={"time": "Datetime_UTC"})
    id_cols = ["Datetime_UTC"]
    value_cols = [c for c in df.columns if "__" in c]
    long = df.melt(id_vars=id_cols, value_vars=value_cols, var_name="key", value_name="value")
    long[["Index", "Stat"]] = long["key"].str.split("__", n=1, expand=True)
    tidy = long.pivot_table(index=["Datetime_UTC", "Index"], columns="Stat", values="value",
                            aggfunc="first", dropna=False).reset_index()
    tidy.columns.name = None

    tidy["N_Valid"] = tidy["N_Valid"].fillna(0).astype(int)
    tidy["N_Total"] = n_total
    tidy["Valid_Fraction"] = tidy["N_Valid"] / n_total
    tidy["Passes_QA"] = (tidy["Valid_Fraction"] >= min_valid_fraction) & (tidy["N_Valid"] >= min_valid_pixels)
    tidy["Solar_Date"] = solar_date(tidy["Datetime_UTC"], longitude).dt.date

    if platforms is not None and len(platforms):
        lookup = {pd.Timestamp(k).date(): v for k, v in platforms.items()}
        tidy["Platform"] = tidy["Solar_Date"].map(lookup)

    pct_cols = sorted([c for c in tidy.columns if c.startswith("P") and c[1:2].isdigit()],
                      key=lambda c: float(c[1:].replace("p", ".")))
    order = (["Datetime_UTC", "Solar_Date"] + (["Platform"] if "Platform" in tidy else [])
             + ["Index", "N_Valid", "N_Total", "Valid_Fraction"]
             + SCENE_STAT_COLUMNS + pct_cols + ["Passes_QA"])
    tidy = tidy[order].sort_values(["Index", "Datetime_UTC"]).reset_index(drop=True)
    return tidy


# ====================================================================================================
# TEMPORAL AGGREGATION
# ====================================================================================================

def period_bins(
    dates,
    step: str,
    n: int = 1,
    anchor: str = "calendar",
    year_start_month: int = 1,
    range_start: Optional[str] = None,
) -> pd.DataFrame:
    """
    Assign each date to an n-month or n-year period.

    Bins are counted in whole months from an anchor month:
    ``bin = floor((month_number - anchor_month_number) / months_per_bin)``.

    * ``anchor="calendar"`` - the anchor is ``year_start_month`` (1 = January), so monthly
      n = 3 gives Jan-Mar, Apr-Jun ...; yearly with ``year_start_month=7`` gives Jul-Jun
      (financial / water years). Multi-year bins start at the first year of ``range_start``.
    * ``anchor="range_start"`` - bins start at the first month of ``range_start``.

    Args:
        dates (array-like): Dates (solar dates recommended).
        step (str): ``"monthly"`` or ``"yearly"``.
        n (int, optional): Number of months / years per bin. Defaults to 1.
        anchor (str, optional): ``"calendar"`` or ``"range_start"``. Defaults to ``"calendar"``.
        year_start_month (int, optional): First month of the year for calendar anchoring.
        range_start (str, optional): Start of the analysis range (``"YYYY-MM"`` or date).
            Required for ``anchor="range_start"`` and for multi-year calendar bins.

    Returns:
        pd.DataFrame: ``Period_Start`` and ``Period_End`` (inclusive last day) per input date.
    """
    if step not in ("monthly", "yearly"):
        raise ValueError("step must be 'monthly' or 'yearly' (daily needs no bins)")
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    months_per_bin = n if step == "monthly" else 12 * n

    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    month_no = d.dt.year * 12 + (d.dt.month - 1)

    if anchor == "calendar":
        if months_per_bin > 12 and range_start is not None:
            start_year = pd.Timestamp(range_start).year
            if pd.Timestamp(range_start).month < year_start_month:
                start_year -= 1
            anchor_no = start_year * 12 + (year_start_month - 1)
        else:
            anchor_no = year_start_month - 1
    elif anchor == "range_start":
        if range_start is None:
            raise ValueError("range_start is required when anchor='range_start'")
        rs = pd.Timestamp(range_start)
        anchor_no = rs.year * 12 + (rs.month - 1)
    else:
        raise ValueError("anchor must be 'calendar' or 'range_start'")

    bin_no = np.floor((month_no - anchor_no) / months_per_bin).astype(int)
    start_no = anchor_no + bin_no * months_per_bin
    end_no = start_no + months_per_bin

    def _to_ts(no):
        return pd.to_datetime({"year": no // 12, "month": no % 12 + 1, "day": 1})

    return pd.DataFrame({
        "Period_Start": _to_ts(start_no).dt.date.values,
        "Period_End": (_to_ts(end_no) - pd.Timedelta(days=1)).dt.date.values,
    })


def range_bounds(time_range: tuple) -> tuple:
    """
    First and last calendar day of a datacube-style time range.

    ``"2025"`` ends on 31 Dec 2025 and ``"2025-07"`` on 31 Jul 2025, matching how the
    datacube interprets partial dates.
    """
    def _end(s):
        s = str(s)
        ts = pd.Timestamp(s)
        if len(s) == 4:
            return (ts + pd.offsets.YearEnd(0)).date()
        if len(s) == 7:
            return (ts + pd.offsets.MonthEnd(0)).date()
        return ts.date()

    return pd.Timestamp(str(time_range[0])).date(), _end(time_range[1])


def step_label(step: str, n: int = 1) -> str:
    """File/label suffix for a temporal step, e.g. ``Daily``, ``Monthly_1``, ``Yearly_2``."""
    return "Daily" if step == "daily" else f"{step.capitalize()}_{int(n)}"


def steps_for(temporal_outputs, sensor: str) -> list:
    """
    Temporal steps for one sensor.

    ``temporal_outputs`` is either one list of ``(step, n)`` used for every sensor, or a dict
    ``{sensor: [(step, n), ...]}`` (e.g. monthly Sentinel-2, 3-monthly Landsat).
    """
    if isinstance(temporal_outputs, dict):
        return [tuple(s) for s in temporal_outputs.get(sensor, [])]
    return [tuple(s) for s in temporal_outputs]


def within_range(scene_df: pd.DataFrame, time_range: Optional[tuple]) -> pd.DataFrame:
    """
    Keep scenes whose solar date lies inside the analysis range.

    Loading is by UTC time, so a scene acquired late on the last UTC day can fall on the next
    solar day (UTC+10 in eastern Australia); this drops it so no period outside the range appears.
    """
    if not time_range or scene_df.empty:
        return scene_df
    rs, re_ = range_bounds(time_range)
    sd = pd.to_datetime(scene_df["Solar_Date"]).dt.date
    return scene_df[(sd >= rs) & (sd <= re_)]


def aggregate_scene_stats(
    scene_df: pd.DataFrame,
    step: str,
    n: int = 1,
    anchor: str = "calendar",
    year_start_month: int = 1,
    time_range: Optional[tuple] = None,
    min_scenes: int = 1,
    qa_only: bool = True,
    fill_gaps: bool = True,
) -> pd.DataFrame:
    """
    Aggregate per-scene statistics to daily, n-monthly or n-yearly periods.

    Period statistics:

    * ``Scene_Mean_*`` - mean / median / std / min / max of the per-scene polygon means
      (every scene weighted equally; the usual "time series of the mean").
    * ``Scene_Median_Median`` - median of the per-scene polygon medians.
    * ``Pooled_Mean`` / ``Pooled_Std`` - exact statistics over every valid pixel observation
      in the period: ``mean = sum(n_i m_i) / N`` and
      ``var = sum(n_i (s_i^2 + m_i^2)) / N - mean^2`` (scene std with ddof = 0).

    Args:
        scene_df (pd.DataFrame): Output of :func:`scene_stats_to_frame`.
        step (str): ``"daily"``, ``"monthly"`` or ``"yearly"``.
        n (int, optional): Months / years per period (ignored for daily).
        anchor (str, optional): Bin anchoring, see :func:`period_bins`.
        year_start_month (int, optional): First month of the year (calendar anchoring).
        time_range (tuple, optional): ``(start, end)`` of the analysis; used for anchoring and
            for flagging periods only partly covered by the range.
        min_scenes (int, optional): Periods with fewer QA-passing scenes get NaN statistics
            (the row is kept so gaps stay visible). Defaults to 1.
        qa_only (bool, optional): Use only scenes with ``Passes_QA``. Defaults to True.
        fill_gaps (bool, optional): Add rows with ``N_Scenes = 0`` for periods in
            ``time_range`` that have no usable scene, so gaps are explicit. Defaults to True.

    Returns:
        pd.DataFrame: Daily -> the (QA-filtered) scene table. Monthly / yearly -> one row per
        index x period.
    """
    df = within_range(scene_df, time_range).copy()
    if qa_only:
        df = df[df["Passes_QA"]]
    if step == "daily":
        return df.reset_index(drop=True)

    range_start = time_range[0] if time_range else None
    bins = period_bins(df["Solar_Date"], step, n=n, anchor=anchor,
                       year_start_month=year_start_month, range_start=range_start)
    df = pd.concat([df.reset_index(drop=True), bins], axis=1)

    # Pixel-pooled moments (exact): sum and sum of squares per scene
    nv = df["N_Valid"].astype(float)
    df["_sum"] = nv * df["Mean"]
    df["_sumsq"] = nv * (df["Std"] ** 2 + df["Mean"] ** 2)

    # Modelled tide of the period's scenes, when the scene table carries it
    tide_aggs = {}
    if "Tide_Model_m_MSL" in df:
        tide_aggs = dict(Tide_Mean_m_MSL=("Tide_Model_m_MSL", "mean"),
                         Tide_Min_m_MSL=("Tide_Model_m_MSL", "min"),
                         Tide_Max_m_MSL=("Tide_Model_m_MSL", "max"))
    if "Tide_Model_m_LAT" in df:
        tide_aggs.update(Tide_Mean_m_LAT=("Tide_Model_m_LAT", "mean"),
                         Tide_Min_m_LAT=("Tide_Model_m_LAT", "min"),
                         Tide_Max_m_LAT=("Tide_Model_m_LAT", "max"))

    grp = df.groupby(["Index", "Period_Start", "Period_End"], sort=True)
    out = grp.agg(
        N_Scenes=("Mean", "count"),
        First_Date=("Solar_Date", "min"),
        Last_Date=("Solar_Date", "max"),
        Scene_Mean_Mean=("Mean", "mean"),
        Scene_Mean_Median=("Mean", "median"),
        Scene_Mean_Std=("Mean", lambda s: s.std(ddof=1) if s.count() > 1 else np.nan),
        Scene_Mean_Min=("Mean", "min"),
        Scene_Mean_Max=("Mean", "max"),
        Scene_Median_Median=("Median", "median"),
        N_Pixel_Obs=("N_Valid", "sum"),
        Mean_Valid_Fraction=("Valid_Fraction", "mean"),
        _sum=("_sum", "sum"),
        _sumsq=("_sumsq", "sum"),
        **tide_aggs,
    ).reset_index()

    N = out["N_Pixel_Obs"].astype(float).replace(0, np.nan)
    out["Pooled_Mean"] = out["_sum"] / N
    var = (out["_sumsq"] / N - out["Pooled_Mean"] ** 2).clip(lower=0)
    out["Pooled_Std"] = np.sqrt(var)
    out = out.drop(columns=["_sum", "_sumsq"])

    stat_cols = [c for c in out.columns if c.startswith(("Scene_", "Pooled_"))]
    out.loc[out["N_Scenes"] < min_scenes, stat_cols] = np.nan

    # Explicit rows (N_Scenes = 0) for periods inside the range with no usable scene
    if fill_gaps and time_range:
        rs, re_ = range_bounds(time_range)
        month_starts = pd.date_range(pd.Timestamp(rs).replace(day=1), re_, freq="MS")
        full = period_bins(month_starts, step, n=n, anchor=anchor,
                           year_start_month=year_start_month, range_start=range_start).drop_duplicates()
        indices = scene_df["Index"].unique()
        grid = full.merge(pd.DataFrame({"Index": indices}), how="cross")
        out = grid.merge(out, on=["Index", "Period_Start", "Period_End"], how="left")
        out["N_Scenes"] = out["N_Scenes"].fillna(0).astype(int)
        out["N_Pixel_Obs"] = out["N_Pixel_Obs"].fillna(0).astype(int)
        out = out.sort_values(["Index", "Period_Start"]).reset_index(drop=True)

    if time_range:
        rs, re_ = range_bounds(time_range)
        out["Complete_Period"] = (out["Period_Start"] >= rs) & (out["Period_End"] <= re_)

    # A single-scene period is one observation, not a period mean
    out["Single_Scene"] = out["N_Scenes"] == 1

    out["Period"] = step_label(step, n)
    lead = ["Index", "Period", "Period_Start", "Period_End"]
    return out[lead + [c for c in out.columns if c not in lead]]


# ====================================================================================================
# CSV EXPORT
# ====================================================================================================

def add_identifiers(df: pd.DataFrame, poly_id, poly_name, poly_type, sensor_label: str) -> pd.DataFrame:
    """Prepend polygon and sensor identifier columns."""
    df = df.copy()
    df.insert(0, "Sensor", sensor_label)
    df.insert(0, "Poly_Type", poly_type)
    df.insert(0, "Poly_Name", poly_name)
    df.insert(0, "Poly_ID", poly_id)
    return df


def export_per_index(
    df: pd.DataFrame,
    folder: Union[str, Path],
    file_stem: str,
    label: str,
) -> list:
    """
    Write one CSV per index: ``<folder>/<file_stem>_<INDEX>_<label>.csv``.

    Args:
        df (pd.DataFrame): Daily or aggregated table with an ``Index`` column.
        folder (str | Path): Output folder (created if needed).
        file_stem (str): Prefix, e.g. ``<Poly>_<Sensor>``.
        label (str): Temporal step label from :func:`step_label`.

    Returns:
        list[tuple]: ``(path, n_rows)`` for each file written.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for idx, sub in df.groupby("Index", sort=False):
        path = folder / f"{file_stem}_{idx}_{label}.csv"
        sub.drop(columns="Index").to_csv(path, index=False)
        written.append((path, len(sub)))
    return written
