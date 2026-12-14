"""
Band Index Composite Workflow (DEA Sandbox)

Per-polygon, per-index temporal composites (e.g. monthly median NDVI) written as
Cloud-Optimised GeoTIFFs from DEA Collection 3 Landsat or Sentinel-2 surface reflectance.
Companion to the time-series workflow: same products, masking, indices and polygon QA, so
a composite and the matching CSV row describe the same scenes.

Key Features:
- Periods from the same n-monthly / n-yearly bins as the CSV workflow (calendar or
  start-of-range anchoring, optional water / financial year start).
- Few, large loads: consecutive periods are grouped into time blocks, each block is loaded
  once (lazily) and every period inside it is composited from that load.
- Scene QA identical to the CSV workflow: a scene enters a composite only if its valid
  fraction *inside the polygon* reaches the threshold.
- Per-pixel statistics (median, mean, percentiles, std, min, max) with a minimum number of
  valid observations per pixel; a valid-observation count raster is written per period.
- Memory guard: the in-memory stack is estimated before each period; indices are processed
  in smaller groups when needed, and the period is skipped with a clear message if even one
  index would not fit.
- COG output with band description and provenance tags (sensor, period, statistic, scenes,
  products), plus an inventory CSV of everything written.
- Optional band export (`CompositeConfig.bands`): the same periods, scene selection and
  statistics applied to the raw reflectance bands, one multi-band COG per resolution group
  (native by default, or every band on one grid), each band labelled (description, tags and
  a JSON sidecar), so any index can be computed later.

Author: Julian Manning
Created: October 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
import json
import math
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd
import xarray as xr

# ---------------- Geospatial ----------------
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin

# ---------------- Visualisation ----------------
import matplotlib.pyplot as plt

# ---------------- Local ----------------
from band_index_catalogue_utility import (
    SENSOR_LABELS, band_groups, index_info, required_measurements, resolve_indices,
)
from band_index_helper_utility import (
    BandIndexConfig,
    discover_products,
    load_sensor_block,
    polygon_centroid_lonlat,
    polygon_folder,
    polygon_geometry,
    polygon_mask,
    read_clean_scenes,
    resolve_output_crs,
    safe_name,
)
from band_index_stats_utility import (
    compute_indices, period_bins, prepare_reflectance, range_bounds, step_label, steps_for,
)


# ====================================================================================================
# CONSTANTS
# ====================================================================================================

SUPPORTED_STATS = ("median", "mean", "std", "min", "max", "p10", "p25", "p75", "p90")


# ====================================================================================================
# CONFIGURATION
# ====================================================================================================

@dataclass
class CompositeConfig:
    """Composite-specific settings (loading / masking settings come from ``BandIndexConfig``)."""

    steps: object = (("monthly", 1),)        # list of (step, n), or {sensor: [(step, n), ...]}
    stats: tuple = ("median",)
    indices: Optional[tuple] = None          # None = the indices in BandIndexConfig
    scene_source: str = "clean"              # "clean" = scenes kept by p200's clean-up (cloud, outlier,
                                             # tide); "qa" = this notebook's own valid-fraction test
    apply_platform_offsets: bool = True      # "clean" only: add p200's Platform_Offset to each scene
    scene_min_valid_fraction: float = 0.75   # "qa" only: same meaning as scene_qa.min_valid_fraction in p200
    min_obs_per_pixel: int = 1               # pixels with fewer valid observations -> NoData
    clip_to_polygon: bool = True             # NoData outside the polygon (False = full bounding box)
    write_count: bool = True                 # valid-observation count raster per period
    max_memory_gb: float = 6.0               # in-memory stack limit per period
    scenes_per_compute: int = 8
    overwrite: bool = False                  # False = skip files that already exist
    subfolder: str = "composites"
    # ---------------- Band export (off by default) ----------------
    bands: bool = False                      # also composite the raw reflectance bands
    band_resolution: dict = field(default_factory=dict)   # {} = native groups; {"sentinel2": 30} = one 30 m grid
    band_extras: tuple = ()                  # Landsat-only groups: "30m_LS89" (coastal), "15m_LS7", "15m_LS89" (pan)
    band_resampling: str = "average"         # reflectance resampling for the band loads (masks stay nearest)

    def __post_init__(self):
        bad = [s for s in self.stats if s not in SUPPORTED_STATS]
        if bad:
            raise ValueError(f"Unsupported statistic(s) {bad}. Use {SUPPORTED_STATS}.")
        if self.scene_source not in ("clean", "qa"):
            raise ValueError("scene_source must be 'clean' (p200 clean-up) or 'qa'.")


# ====================================================================================================
# PERIOD PLANNING
# ====================================================================================================

def plan_periods(time_range: tuple, step: str, n: int = 1, anchor: str = "calendar",
                 year_start_month: int = 1, dates=None) -> pd.DataFrame:
    """
    Every period of a step that overlaps the time range.

    Args:
        time_range (tuple): Datacube-style ``(start, end)``.
        step (str): ``"daily"``, ``"monthly"`` or ``"yearly"``. Daily = one period per (solar) day.
        n (int, optional): Months / years per period.
        anchor (str, optional): ``"calendar"`` or ``"range_start"``.
        year_start_month (int, optional): First month of the year (calendar anchoring).
        dates (iterable of date, optional): Daily only: just these days (e.g. the scenes p200 kept);
            ``None`` = every day in the range.

    Returns:
        pd.DataFrame: ``Period_Start``, ``Period_End`` (inclusive), ``Load_Start``, ``Load_End``
        (the part inside the time range), ``Complete_Period`` and ``Period_Label``.
    """
    rs, re_ = range_bounds(time_range)
    if step == "daily":
        days = (sorted(d for d in set(dates) if rs <= d <= re_) if dates is not None
                else list(pd.date_range(rs, re_, freq="D").date))
        return pd.DataFrame({"Period_Start": days, "Period_End": days, "Load_Start": days, "Load_End": days,
                             "Complete_Period": True,
                             "Period_Label": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in days]})
    months = pd.date_range(pd.Timestamp(rs).replace(day=1), re_, freq="MS")
    bins = period_bins(months, step, n=n, anchor=anchor, year_start_month=year_start_month,
                       range_start=time_range[0]).drop_duplicates().reset_index(drop=True)
    bins["Load_Start"] = bins["Period_Start"].apply(lambda d: max(d, rs))
    bins["Load_End"] = bins["Period_End"].apply(lambda d: min(d, re_))
    bins["Complete_Period"] = (bins["Period_Start"] >= rs) & (bins["Period_End"] <= re_)
    months_per = n if step == "monthly" else 12 * n
    if months_per == 1:
        bins["Period_Label"] = [pd.Timestamp(d).strftime("%Y-%m") for d in bins["Period_Start"]]
    elif step == "yearly" and n == 1 and year_start_month == 1:
        bins["Period_Label"] = [pd.Timestamp(d).strftime("%Y") for d in bins["Period_Start"]]
    else:
        bins["Period_Label"] = [f"{pd.Timestamp(a):%Y-%m}_to_{pd.Timestamp(b):%Y-%m}"
                                for a, b in zip(bins["Period_Start"], bins["Period_End"])]
    return bins


def group_periods(periods: pd.DataFrame, block_years: Optional[float]) -> list:
    """
    Group consecutive periods into load blocks of roughly ``block_years`` (never splitting a period).

    Args:
        periods (pd.DataFrame): Output of :func:`plan_periods`.
        block_years (float, optional): Target block length; ``None`` = one period per block.

    Returns:
        list[pd.DataFrame]: One table of periods per load block.
    """
    if not block_years:
        return [periods.iloc[[i]] for i in range(len(periods))]
    groups, current, start = [], [], None
    for i, row in periods.iterrows():
        if start is None:
            start = pd.Timestamp(row["Load_Start"])
        current.append(i)
        span_years = (pd.Timestamp(row["Load_End"]) - start).days / 365.25
        if span_years >= block_years * 0.98:
            groups.append(periods.loc[current])
            current, start = [], None
    if current:
        groups.append(periods.loc[current])
    return groups


def _kept_dates(plan: Optional[dict]):
    """Solar dates p200 kept (daily periods), or ``None`` without a clean plan (every day is tried)."""
    return None if plan is None else [d for d, v in plan.items() if v["keep"]]


def _stats_for(lab: str, ccfg) -> tuple:
    """Daily files hold the scene itself (statistic ``scene``); other steps use ``ccfg.stats``."""
    return ("scene",) if lab == "Daily" else tuple(ccfg.stats)


# ====================================================================================================
# COMPOSITING
# ====================================================================================================

def _stat(stack: np.ndarray, stat: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
        if stat in ("median", "scene"):   # "scene" = daily: one scene per solar day
            return np.nanmedian(stack, axis=0)
        if stat == "mean":
            return np.nanmean(stack, axis=0)
        if stat == "std":
            return np.nanstd(stack, axis=0)
        if stat == "min":
            return np.nanmin(stack, axis=0)
        if stat == "max":
            return np.nanmax(stack, axis=0)
        if stat.startswith("p"):
            return np.nanpercentile(stack, float(stat[1:]), axis=0)
    raise ValueError(stat)


def write_geotiff(array: np.ndarray, x: np.ndarray, y: np.ndarray, resolution: float, crs: str,
                  path: Path, description="", tags: Optional[dict] = None,
                  band_tags: Optional[list] = None) -> Path:
    """
    Write a float32 band (2-D) or band stack (3-D) as a Cloud-Optimised GeoTIFF (NaN = NoData).

    The geotransform is built from the pixel-centre coordinates of the datacube grid.

    Args:
        array (np.ndarray): 2-D array (y, x) or 3-D stack (band, y, x).
        x (np.ndarray): Pixel-centre x coordinates (ascending).
        y (np.ndarray): Pixel-centre y coordinates (descending).
        resolution (float): Pixel size in CRS units.
        crs (str): ``"EPSG:xxxx"``.
        path (Path): Output file.
        description (str | list[str], optional): Band description (e.g. ``NDVI median``), one per band.
        tags (dict, optional): Metadata tags written to the file.
        band_tags (list[dict], optional): Per-band metadata tags, one dict per band.

    Returns:
        Path: The file written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_origin(float(x[0]) - resolution / 2.0, float(y[0]) + resolution / 2.0,
                            resolution, resolution)
    data = array.astype("float32")
    data = data[None] if data.ndim == 2 else data
    profile = dict(width=data.shape[2], height=data.shape[1], count=data.shape[0], dtype="float32",
                   crs=crs, transform=transform, nodata=np.nan)
    try:
        with rasterio.open(path, "w", driver="COG", compress="DEFLATE", predictor=3,
                           blocksize=256, overview_resampling="average", **profile) as dst:
            _fill(dst, data, description, tags, band_tags)
    except Exception:
        # GDAL builds without the COG driver: tiled GeoTIFF with internal overviews
        with rasterio.open(path, "w", driver="GTiff", compress="DEFLATE", predictor=3,
                           tiled=True, blockxsize=256, blockysize=256, **profile) as dst:
            _fill(dst, data, description, tags, band_tags)
            factors = [f for f in (2, 4, 8, 16) if min(data.shape[1:]) // f >= 64]
            if factors:
                dst.build_overviews(factors, rasterio.enums.Resampling.average)
    return path


def _fill(dst, data, description, tags, band_tags=None):
    dst.write(data)
    for i, d in enumerate([description] if isinstance(description, str) else description, start=1):
        if d:
            dst.set_band_description(i, d)
    if tags:
        dst.update_tags(**{k: str(v) for k, v in tags.items()})
    for i, bt in enumerate(band_tags or [], start=1):
        dst.update_tags(i, **{k: str(v) for k, v in bt.items()})


def composite_file(folder: Path, stem: str, index: str, step_lab: str, stat: str, period_label: str) -> Path:
    """``<folder>/<INDEX>/<stem>_<INDEX>_<Step>_<stat>_<period>.tif``"""
    return folder / index / f"{stem}_{index}_{step_lab}_{stat}_{period_label}.tif"


def band_file(folder: Path, stem: str, group: str, step_lab: str, stat: str, period_label: str) -> Path:
    """``<folder>/BANDS/<group>/<stem>_<group>_<Step>_<stat>_<period>.tif`` (e.g. group ``20m``)."""
    return folder / "BANDS" / group / f"{stem}_{group}_{step_lab}_{stat}_{period_label}.tif"


def count_file(folder: Path, stem: str, step_lab: str, period_label: str) -> Path:
    """``<folder>/Valid_Count/<stem>_ValidCount_<Step>_<period>.tif``"""
    return folder / "Valid_Count" / f"{stem}_ValidCount_{step_lab}_{period_label}.tif"


def _period_outputs_exist(folder, stem, indices, step_lab, stats, label, write_count):
    paths = [composite_file(folder, stem, i, step_lab, s, label) for i in indices for s in stats]
    if write_count:
        paths.append(count_file(folder, stem, step_lab, label))
    return all(p.exists() for p in paths)


def composite_polygon_sensor(
    dc,
    cfg: BandIndexConfig,
    ccfg: CompositeConfig,
    gdf: gpd.GeoDataFrame,
    row_idx: int,
    sensor: str,
    products: list,
    output_crs: str,
) -> list:
    """
    Write every requested composite for one polygon and one sensor.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        cfg (BandIndexConfig): Loading, masking and time settings (shared with the CSV workflow).
        ccfg (CompositeConfig): Composite settings.
        gdf (gpd.GeoDataFrame): Polygons from ``read_polygons``.
        row_idx (int): Row of the polygon.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        products (list[str]): Products for this sensor.
        output_crs (str): ``"EPSG:xxxx"``.

    Returns:
        list[dict]: One inventory record per period x index x statistic (plus count rasters).
    """
    poly = gdf.iloc[row_idx]
    gdf_row = gdf.iloc[[row_idx]].to_crs(output_crs)
    sensor_label = SENSOR_LABELS[sensor]
    indices = resolve_indices(list(ccfg.indices or cfg.indices), sensor, verbose=True)
    measurements = required_measurements(indices, sensor, s2_nir=cfg.s2_nir)
    geopolygon = polygon_geometry(gdf_row)
    lon, _ = polygon_centroid_lonlat(gdf_row)
    res = float(cfg.resolution.get(sensor))
    folder = polygon_folder(cfg, sensor, poly) / ccfg.subfolder
    stem = f"{safe_name(poly['Poly_ID'])}_{safe_name(poly['Poly_Name'])}_{safe_name(sensor_label)}"
    records = []
    plan = scene_plan(cfg, ccfg, sensor, poly, indices)

    for step, n in steps_for(ccfg.steps, sensor):
        lab = step_label(step, n)
        periods = plan_periods(cfg.time_ranges[sensor], step, n=n, anchor=cfg.anchor,
                               year_start_month=cfg.year_start_month,
                               dates=_kept_dates(plan) if step == "daily" else None)
        todo = periods[[not _period_outputs_exist(folder, stem, indices, lab, _stats_for(lab, ccfg), p,
                                                  ccfg.write_count and lab != "Daily")
                        or ccfg.overwrite for p in periods["Period_Label"]]]
        print(f"🧩 {sensor_label} | {poly['Poly_ID']} {poly['Poly_Name']} | {lab}: "
              f"{len(todo)} of {len(periods)} period(s) to composite, indices {indices}")
        if todo.empty:
            continue

        for block in group_periods(todo, cfg.time_block_years.get(sensor)):
            # Periods are defined on solar dates but loads are by UTC: a scene late on the UTC day
            # before a block (UTC+10 here) belongs to the block's first period, so pad the load by a
            # day each side; scenes are then assigned to periods by solar date, so none is used twice
            b_start = str(pd.Timestamp(block["Load_Start"].min()) - pd.Timedelta(days=1))[:10]
            b_end = str(pd.Timestamp(block["Load_End"].max()) + pd.Timedelta(days=1))[:10]
            ds = load_sensor_block(dc, cfg, sensor, products, geopolygon, (b_start, b_end),
                                   measurements, output_crs, indices=indices)
            if ds is None:
                for _, p in block.iterrows():
                    records.append(_record(poly, sensor_label, lab, p, None, None, 0, 0, None, "no_data"))
                continue
            mask = polygon_mask(gdf_row, ds, all_touched=cfg.all_touched).values.astype(bool)
            n_poly = int(mask.sum())
            solar = (pd.to_datetime(ds["time"].values) + pd.to_timedelta(lon / 15.0, unit="h")).normalize()
            solar_dates = np.array([d.date() for d in solar])
            x, y = ds["x"].values, ds["y"].values

            for _, p in block.iterrows():
                in_period = np.flatnonzero((solar_dates >= p["Load_Start"]) & (solar_dates <= p["Load_End"]))
                records.extend(_composite_period(
                    ds, in_period, mask, n_poly, x, y, res, output_crs, sensor, sensor_label,
                    indices, cfg, ccfg, folder, stem, lab, p, poly, products,
                    plan=plan, solar_dates=solar_dates))
            del ds
    return records


def band_composites_polygon_sensor(
    dc,
    cfg: BandIndexConfig,
    ccfg: CompositeConfig,
    gdf: gpd.GeoDataFrame,
    row_idx: int,
    sensor: str,
    products: list,
    output_crs: str,
) -> list:
    """
    Band export: composite the raw reflectance bands for one polygon and one sensor.

    One multi-band COG per resolution group, period and statistic (see ``band_groups``): native
    resolution by default (S2 10 / 20 / 60 m), or every band on ``ccfg.band_resolution[sensor]``.
    Scene selection, periods, statistics, minimum observations and polygon clip are the same as for
    the index composites; platform offsets are not applied (they are per index). Optional
    platform-specific Landsat groups load only the products of those platforms.

    Returns:
        list[dict]: One inventory record per group x period x statistic (``Index`` = group name).
    """
    poly = gdf.iloc[row_idx]
    gdf_row = gdf.iloc[[row_idx]].to_crs(output_crs)
    sensor_label = SENSOR_LABELS[sensor]
    geopolygon = polygon_geometry(gdf_row)
    lon, _ = polygon_centroid_lonlat(gdf_row)
    folder = polygon_folder(cfg, sensor, poly) / ccfg.subfolder
    stem = f"{safe_name(poly['Poly_ID'])}_{safe_name(poly['Poly_Name'])}_{safe_name(sensor_label)}"
    plan = scene_plan(cfg, ccfg, sensor, poly, [])
    groups = band_groups(sensor, ccfg.band_resolution.get(sensor),
                         ccfg.band_extras if sensor == "landsat" else ())
    resampling = {**cfg.resampling, "*": ccfg.band_resampling}
    records = []

    for g in groups:
        markers = g["product_markers"]
        g_products = [p for p in products if not markers or any(m in p for m in markers)]
        if not g_products:
            print(f"   {g['group']}: no products for this group in {products}, skipped")
            continue
        band_map = {b["label"]: b["dea"] for b in g["bands"]}
        for step, n in steps_for(ccfg.steps, sensor):
            lab = step_label(step, n)
            periods = plan_periods(cfg.time_ranges[sensor], step, n=n, anchor=cfg.anchor,
                                   year_start_month=cfg.year_start_month,
                                   dates=_kept_dates(plan) if step == "daily" else None)
            todo = periods[[ccfg.overwrite or not all(
                band_file(folder, stem, g["group"], lab, s, p).exists() for s in _stats_for(lab, ccfg))
                for p in periods["Period_Label"]]]
            print(f"🎛️ {sensor_label} | {poly['Poly_ID']} {poly['Poly_Name']} | bands {g['group']} "
                  f"({g['resolution']:g} m, {len(band_map)} bands) | {lab}: {len(todo)} of {len(periods)} period(s)")
            if todo.empty:
                continue
            for block in group_periods(todo, cfg.time_block_years.get(sensor)):
                # same UTC / solar-date padding as composite_polygon_sensor
                b_start = str(pd.Timestamp(block["Load_Start"].min()) - pd.Timedelta(days=1))[:10]
                b_end = str(pd.Timestamp(block["Load_End"].max()) + pd.Timedelta(days=1))[:10]
                ds = load_sensor_block(dc, cfg, sensor, g_products, geopolygon, (b_start, b_end),
                                       list(dict.fromkeys(band_map.values())), output_crs,
                                       resolution=g["resolution"], resampling=resampling)
                if ds is None:
                    for _, p in block.iterrows():
                        records.append(_record(poly, sensor_label, lab, p, g["group"], None, 0, 0, None, "no_data"))
                    continue
                mask = polygon_mask(gdf_row, ds, all_touched=cfg.all_touched).values.astype(bool)
                n_poly = int(mask.sum())
                solar = (pd.to_datetime(ds["time"].values) + pd.to_timedelta(lon / 15.0, unit="h")).normalize()
                solar_dates = np.array([d.date() for d in solar])
                x, y = ds["x"].values, ds["y"].values
                for _, p in block.iterrows():
                    in_period = np.flatnonzero((solar_dates >= p["Load_Start"]) & (solar_dates <= p["Load_End"]))
                    records.extend(_composite_period(
                        ds, in_period, mask, n_poly, x, y, float(g["resolution"]), output_crs, sensor,
                        sensor_label, list(band_map), cfg, ccfg, folder, stem, lab, p, poly, g_products,
                        plan=plan, solar_dates=solar_dates, band_group=g))
                del ds
    return records


def scene_plan(cfg: BandIndexConfig, ccfg: CompositeConfig, sensor: str, poly, indices: list) -> Optional[dict]:
    """
    Scene decisions from p200's clean scene table, keyed by solar date.

    Returns ``None`` for ``scene_source="qa"``. Otherwise
    ``{solar_date: {"keep": bool, "offset": {index: value}, "tide": m MSL}}``; a loaded scene missing from the
    table (p200 never saw it) is treated as not kept.
    """
    if ccfg.scene_source != "clean":
        return None
    clean = read_clean_scenes(cfg, sensor, poly)
    if clean is None:
        raise FileNotFoundError(
            f"No clean scene table for {poly['Poly_ID']} {poly['Poly_Name']} ({SENSOR_LABELS[sensor]}) "
            f"under {cfg.output_folder}. Run p200 (with the clean-up step) first, or set composites.scene_source: qa in project_config.yml.")
    missing = [i for i in indices if i not in set(clean["Index"])]
    if missing:
        raise KeyError(f"p200 clean table has no {missing}; run p200 with these indices.")
    has_offset = ccfg.apply_platform_offsets and "Platform_Offset" in clean
    has_tide = "Tide_Model_m_MSL" in clean
    plan = {}
    for d, sub in clean.groupby("Solar_Date"):
        plan[d] = {"keep": bool(sub["Keep"].any()),
                   "offset": dict(zip(sub["Index"], sub["Platform_Offset"].fillna(0.0)))
                   if has_offset else {},
                   "tide": float(sub["Tide_Model_m_MSL"].iloc[0]) if has_tide else np.nan}
    return plan


def _composite_period(ds, in_period, mask, n_poly, x, y, res, crs, sensor, sensor_label,
                      indices, cfg, ccfg, folder, stem, lab, p, poly, products,
                      plan=None, solar_dates=None, band_group=None):
    """
    Composite one period (all indices and statistics) and write the rasters.

    With a ``plan`` (p200 clean table) a scene is used only if p200 kept it, and its platform
    offset is added to the index values; otherwise the polygon valid-fraction test decides.
    With a ``band_group`` (band export) ``indices`` are band labels: the reflectance itself is
    composited and written as one multi-band file per statistic, without offsets or count raster.
    """
    band_map = {b["label"]: b["dea"] for b in band_group["bands"]} if band_group else None
    band_comps = {}
    daily = lab == "Daily"
    stats = _stats_for(lab, ccfg)
    t0 = time.time()
    label = p["Period_Label"]
    if in_period.size == 0:
        if daily:
            return []   # most days have no scene: no record, no message
        print(f"   {label}: no scenes")
        return [_record(poly, sensor_label, lab, p, None, None, 0, 0, None, "no_scenes")]

    # ---- memory guard: stack = scenes x indices x pixels (float32) ----
    per_index_gb = in_period.size * mask.size * 4 / 1e9
    group = max(1, int(ccfg.max_memory_gb // max(per_index_gb, 1e-9)))
    if per_index_gb > ccfg.max_memory_gb:
        msg = (f"one index needs ~{per_index_gb:.1f} GB (> performance.max_memory_gb = {ccfg.max_memory_gb}); "
               "use a shorter step, coarser resolution or a smaller polygon")
        print(f"\x1b[91m   {label}: skipped — {msg}\x1b[0m")
        return [_record(poly, sensor_label, lab, p, None, None, int(in_period.size), 0, None, f"skipped: {msg}")]
    index_groups = [indices[i:i + group] for i in range(0, len(indices), group)]

    records, kept_total, count = [], None, None
    for idx_group in index_groups:
        stacks = {i: [] for i in idx_group}
        valid_stack, kept, used_dates = [], 0, []
        step = max(1, ccfg.scenes_per_compute)
        for c0 in range(0, in_period.size, step):
            chunk = in_period[c0:c0 + step]
            if plan is not None:
                # p200 decided: skip scenes it did not keep without reading them
                chunk_dates = solar_dates[chunk]
                chunk = chunk[np.array([plan.get(d, {}).get("keep", False) for d in chunk_dates], dtype=bool)]
                if chunk.size == 0:
                    continue
            sub = ds.isel(time=chunk).compute()
            refl = prepare_reflectance(sub, sensor, s2_nir=cfg.s2_nir, mask_negative=cfg.mask_negative,
                                       band_map=band_map)
            valid = np.ones((refl.sizes["time"],) + mask.shape, dtype=bool)
            for var in refl.data_vars:
                if not str(var).startswith("fc_"):   # scene validity = reflectance (cloud) mask only
                    valid &= np.isfinite(refl[var].values)
            if plan is not None:
                keep = np.arange(chunk.size)
            else:
                frac = (valid & mask).reshape(valid.shape[0], -1).sum(1) / max(n_poly, 1)
                keep = np.flatnonzero(frac >= ccfg.scene_min_valid_fraction)
            if keep.size:
                idx_ds = (refl.isel(time=keep)[idx_group] if band_map
                          else compute_indices(refl.isel(time=keep), idx_group))
                for i in idx_group:
                    arr = idx_ds[i].values.astype("float32")
                    if plan is not None and not band_map:
                        off = np.array([plan[d]["offset"].get(i, 0.0) for d in solar_dates[chunk[keep]]],
                                       dtype="float32")
                        arr = arr + off[:, None, None]
                    stacks[i].append(arr)
                valid_stack.append(valid[keep])
                kept += keep.size
                if plan is not None:
                    used_dates.extend(solar_dates[chunk[keep]])
            del sub, refl
        kept_total = kept
        if kept == 0:
            break
        valid_all = np.concatenate(valid_stack, axis=0)
        count = valid_all.sum(axis=0).astype("float32")
        tides = np.array([plan[d]["tide"] for d in used_dates], dtype=float) if plan is not None else np.array([])
        tide_mean = float(np.nanmean(tides)) if np.isfinite(tides).any() else np.nan

        for i in idx_group:
            stack = np.concatenate(stacks[i], axis=0)
            n_obs = np.isfinite(stack).sum(axis=0)
            for stat in stats:
                comp = _stat(stack, stat).astype("float32")
                comp[n_obs < ccfg.min_obs_per_pixel] = np.nan
                if ccfg.clip_to_polygon:
                    comp[~mask] = np.nan
                if band_map:
                    band_comps.setdefault(stat, {})[i] = comp
                    continue
                path = composite_file(folder, stem, i, lab, stat, label)
                tags = _tags(poly, sensor_label, i, stat, lab, p, kept, in_period.size, products, ccfg, tide_mean)
                write_geotiff(comp, x, y, res, crs, path, description=f"{i} {stat}", tags=tags)
                inside = comp[mask]
                records.append(_record(poly, sensor_label, lab, p, i, stat, int(in_period.size), kept,
                                       path, "ok", float(np.nanmean(inside)) if np.isfinite(inside).any() else np.nan,
                                       float(np.isfinite(inside).mean()), tide_mean))
            del stack, stacks[i]

    if not kept_total and daily:
        return []
    if not kept_total:
        why = "none kept by the p200 clean-up" if plan is not None else "none pass polygon QA"
        print(f"   {label}: {in_period.size} scene(s), {why}")
        return [_record(poly, sensor_label, lab, p, None, None, int(in_period.size), 0, None, "no_scene_passed_qa")]

    if band_map:
        return records + _write_band_stacks(band_comps, band_group, band_map, x, y, res, crs, folder, stem,
                                            lab, p, poly, sensor_label, kept_total, in_period.size,
                                            products, ccfg, tide_mean, mask, label, t0)

    if ccfg.write_count and count is not None and not daily:   # daily count is 0/1: not written
        if ccfg.clip_to_polygon:
            count[~mask] = np.nan
        path = count_file(folder, stem, lab, label)
        write_geotiff(count, x, y, res, crs, path, description="valid observations",
                      tags=_tags(poly, sensor_label, "ValidCount", "count", lab, p, kept_total,
                                 in_period.size, products, ccfg, tide_mean))
        records.append(_record(poly, sensor_label, lab, p, "ValidCount", "count", int(in_period.size),
                               kept_total, path, "ok", float(np.nanmean(count[mask])), 1.0, tide_mean))
    print(f"   {label}: {kept_total}/{in_period.size} scenes used → "
          f"{len(indices) * len(stats)} composite(s) ({time.time() - t0:.0f}s)")
    return records


def _write_band_stacks(band_comps, band_group, band_map, x, y, res, crs, folder, stem, lab, p, poly,
                       sensor_label, kept, total, products, ccfg, tide_mean, mask, label, t0):
    """Write one labelled multi-band COG (+ JSON sidecar) per statistic for a band group."""
    records = []
    keys = ("label", "dea", "spyndex", "native_res", "wavelength_nm", "platforms")
    band_tags = [{k: b[k] for k in keys} for b in band_group["bands"]]
    for stat, comps in band_comps.items():
        stack = np.stack([comps[b] for b in band_map])
        path = band_file(folder, stem, band_group["group"], lab, stat, label)
        tags = _tags(poly, sensor_label, band_group["group"], stat, lab, p, kept, total, products, ccfg, tide_mean)
        tags.update({"BANDS": ", ".join(band_map), "RESOLUTION_M": band_group["resolution"],
                     "UNITS": "surface reflectance, 0-1 (DEA NBART x 1e-4)"})
        write_geotiff(stack, x, y, res, crs, path, description=list(band_map), tags=tags, band_tags=band_tags)
        path.with_suffix(".json").write_text(json.dumps(
            {"bands": band_tags, "tags": {k: str(v) for k, v in tags.items()}}, indent=2), encoding="utf-8")
        inside = stack[:, mask]
        records.append(_record(poly, sensor_label, lab, p, band_group["group"], stat, int(total), kept,
                               path, "ok", np.nan, float(np.isfinite(inside).all(axis=0).mean()), tide_mean))
    print(f"   {label}: {kept}/{total} scenes used → {len(band_comps)} band file(s) "
          f"{band_group['group']} ({time.time() - t0:.0f}s)")
    return records


def _formula_ref(index) -> str:
    try:
        return index_info(index)["reference"]
    except (KeyError, ImportError):   # band groups and ValidCount are not indices
        return ""


def _tags(poly, sensor_label, index, stat, lab, p, kept, total, products, ccfg, tide_mean=np.nan):
    return {
        "TIDE_MEAN_M_MSL": "" if not np.isfinite(tide_mean) else round(tide_mean, 3),
        "INDEX": index, "STATISTIC": stat, "STEP": lab, "SENSOR": sensor_label,
        "PERIOD_START": p["Period_Start"], "PERIOD_END": p["Period_End"],
        "COMPLETE_PERIOD": bool(p["Complete_Period"]),
        "SCENES_USED": kept, "SCENES_IN_PERIOD": total,
        "SCENE_SOURCE": "p200 clean-up (polygon QA / missed cloud / outlier / optional tide)" if ccfg.scene_source == "clean"
        else f"polygon valid fraction >= {ccfg.scene_min_valid_fraction}",
        "PLATFORM_OFFSETS": bool(ccfg.scene_source == "clean" and ccfg.apply_platform_offsets),
        "MIN_OBS_PER_PIXEL": ccfg.min_obs_per_pixel,
        "POLY_ID": poly["Poly_ID"], "POLY_NAME": poly["Poly_Name"], "POLY_TYPE": poly["Poly_Type"],
        "PRODUCTS": ", ".join(products), "SOURCE": "DEA Collection 3 ARD (NBART)",
        "FORMULA_REF": _formula_ref(index),
    }


def _record(poly, sensor_label, lab, p, index, stat, n_scenes, n_used, path, status,
            mean_inside=np.nan, coverage=np.nan, tide_mean=np.nan):
    return {
        "Sensor": sensor_label, "Poly_ID": poly["Poly_ID"], "Poly_Name": poly["Poly_Name"],
        "Poly_Type": poly["Poly_Type"], "Step": lab, "Period": p["Period_Label"],
        "Period_Start": p["Period_Start"], "Period_End": p["Period_End"],
        "Complete_Period": bool(p["Complete_Period"]), "Index": index, "Statistic": stat,
        "N_Scenes_In_Period": n_scenes, "N_Scenes_Used": n_used,
        "Mean_In_Polygon": mean_inside, "Polygon_Coverage": coverage, "Tide_Mean_Used_m_MSL": tide_mean,
        "Status": status, "Path": str(path) if path else "",
    }


# ====================================================================================================
# PIPELINE: ALL POLYGONS x ALL SENSORS
# ====================================================================================================

def run_composites(dc, cfg: BandIndexConfig, ccfg: CompositeConfig, gdf: gpd.GeoDataFrame,
                   polygon_rows=None) -> pd.DataFrame:
    """
    Composite every selected polygon for every sensor; failures are logged and skipped.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        cfg (BandIndexConfig): Loading, masking and time settings.
        ccfg (CompositeConfig): Composite settings.
        gdf (gpd.GeoDataFrame): Polygons from ``read_polygons``.
        polygon_rows (list[int], optional): Rows to run; ``None`` = all.

    Returns:
        pd.DataFrame: Inventory of every composite (also written to
        ``OUTPUT/Composite_Inventory.csv``, appended across runs).
    """
    out_root = Path(cfg.output_folder)
    out_root.mkdir(parents=True, exist_ok=True)
    pd.Series(_jsonable_dict(asdict(ccfg))).to_csv(out_root / "Composite_Config.csv", header=["Value"])

    output_crs = resolve_output_crs(gdf, cfg.output_crs)
    rows = list(range(len(gdf))) if polygon_rows is None else list(polygon_rows)
    records = []
    for sensor in cfg.sensors:
        products = cfg.products.get(sensor) or discover_products(dc, sensor, cfg.include_provisional)
        cfg.products[sensor] = products
        for i in rows:
            poly = gdf.iloc[i]
            try:
                records.extend(composite_polygon_sensor(dc, cfg, ccfg, gdf, i, sensor, products, output_crs))
                if ccfg.bands:
                    records.extend(band_composites_polygon_sensor(dc, cfg, ccfg, gdf, i, sensor, products,
                                                                  output_crs))
            except Exception as exc:
                traceback.print_exc()
                print(f"\x1b[91m❌ {SENSOR_LABELS[sensor]} | {poly['Poly_ID']}: {exc}\x1b[0m")
                records.append({"Sensor": SENSOR_LABELS[sensor], "Poly_ID": poly["Poly_ID"],
                                "Poly_Name": poly["Poly_Name"], "Status": f"error: {exc!r}"})

    inv = pd.DataFrame(records)
    path = out_root / "Composite_Inventory.csv"
    if path.exists() and not inv.empty:
        old = pd.read_csv(path)
        inv_all = pd.concat([old, inv], ignore_index=True)
        inv_all = inv_all.drop_duplicates(subset=[c for c in ("Sensor", "Poly_ID", "Step", "Period",
                                                                 "Index", "Statistic") if c in inv_all],
                                          keep="last")
    else:
        inv_all = inv
    if not inv_all.empty:
        inv_all.to_csv(path, index=False)
    return inv


def _jsonable_dict(d):
    return {k: (str(v) if isinstance(v, (list, tuple, dict)) else v) for k, v in d.items()}


# ====================================================================================================
# QUICK-LOOK
# ====================================================================================================

def plot_composite_grid(inventory: pd.DataFrame, poly_id, index: str, stat: str = "median",
                        step: Optional[str] = None, sensor_label: Optional[str] = None,
                        max_panels: int = 12, ncols: int = 4, save_path=None, show=True):
    """
    Grid of composites for one polygon / index / statistic, read back from the GeoTIFFs.

    Args:
        inventory (pd.DataFrame): Output of :func:`run_composites` (or the inventory CSV).
        poly_id: Polygon ID.
        index (str): Index name.
        stat (str, optional): Statistic. Defaults to ``"median"``.
        step (str, optional): Step label, e.g. ``"Monthly_1"``; ``None`` = the first step found.
        sensor_label (str, optional): ``"Landsat"`` / ``"Sentinel-2"``; ``None`` = any.
        max_panels (int, optional): Maximum periods shown (latest first). Defaults to 12.
        ncols (int, optional): Columns in the grid.
        save_path (str | Path, optional): PNG path.
        show (bool, optional): Display the figure.
    """
    sel = inventory[(inventory["Poly_ID"].astype(str) == str(poly_id)) & (inventory["Index"] == index)
                    & (inventory["Statistic"] == stat) & (inventory["Status"] == "ok")]
    if sensor_label:
        sel = sel[sel["Sensor"] == sensor_label]
    if not sel.empty:
        sel = sel[sel["Step"] == (step or sel["Step"].iloc[0])]
    sel = sel.sort_values("Period_Start").tail(max_panels)
    if sel.empty:
        print("No composites to show for that selection.")
        return
    arrays = []
    for _, r in sel.iterrows():
        with rasterio.open(r["Path"]) as src:
            arrays.append((src.read(1), src.bounds))
    vmin, vmax = index_info(index)["range"] or np.nanpercentile(
        np.concatenate([a.ravel() for a, _ in arrays]), [2, 98])   # spyndex indices have no fixed range
    nrows = math.ceil(len(sel) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False,
                             layout="constrained")
    im = None
    for ax, (_, r), (arr, b) in zip(axes.ravel(), sel.iterrows(), arrays):
        im = ax.imshow(arr, cmap="RdYlGn", vmin=vmin, vmax=vmax, extent=[b.left, b.right, b.bottom, b.top])
        ax.set_title(f"{r['Period']}  (n={int(r['N_Scenes_Used'])})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.ravel()[len(sel):]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label=f"{index} {stat}")
    fig.suptitle(f"{sel['Poly_Name'].iloc[0]} — {index} {stat} — {sel['Step'].iloc[0]}")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.show() if show else plt.close(fig)
