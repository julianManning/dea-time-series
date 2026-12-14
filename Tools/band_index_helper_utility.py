"""
Band Index Time-Series Workflow (DEA Sandbox)

Per-polygon, per-index time series of spectral band indices from Digital Earth Australia
(DEA) Collection 3 Landsat and Sentinel-2 surface reflectance, exported as CSV at daily
(per scene), n-monthly and n-yearly time steps.

Key Features:
- Product discovery from the live datacube (every `ga_ls*_ard_3` and `ga_s2*m_ard_3`
  product, so Sentinel-2C and later platforms are never silently omitted).
- Each sensor is queried separately with its own time range and resolution; the polygon
  loop loads only the polygon's own bounding box.
- Band-minimal loading: only the measurements the selected indices use are read.
- Time-blocked loading (e.g. 2 years at a time) with a compute per block, keeping memory
  well inside the 15 GB Sandbox limit regardless of the length of the record.
- Polygon-level QA: valid-pixel fraction is measured inside the polygon (load_ard's
  `min_gooddata` only sees the bounding box).
- Resumable: a per-polygon scene-statistics cache is written with its run settings; a
  re-run with the same settings skips the load, and new aggregations need no reload.

Author: Julian Manning
Created: September 2025 (revised October 2026)
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
import inspect
import json
import re
import time
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Union

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd
import xarray as xr

# ---------------- Geospatial ----------------
import geopandas as gpd

# ---------------- Local ----------------
from band_index_catalogue_utility import (
    NATIVE_RESOLUTION,
    SENSOR_LABELS,
    fc_measurements,
    required_measurements,
    resolve_indices,
)
from band_index_stats_utility import (
    add_identifiers,
    aggregate_scene_stats,
    compute_indices,
    export_per_index,
    prepare_reflectance,
    range_bounds,
    scene_statistics,
    scene_stats_to_frame,
    select_polygon_pixels,
    step_label,
    steps_for,
    within_range,
)


# ====================================================================================================
# CONSTANTS
# ====================================================================================================

PRODUCT_PATTERNS = {
    "landsat": r"^ga_ls\d[a-z]_ard_3$",            # ga_ls5t, ga_ls7e, ga_ls8c, ga_ls9c ...
    "sentinel2": r"^ga_s2[a-z]m_ard_3$",           # ga_s2am, ga_s2bm, ga_s2cm ...
}
PROVISIONAL_PATTERNS = {
    "landsat": r"^ga_ls\d[a-z]_ard_provisional_3$",
    "sentinel2": r"^ga_s2[a-z]m_ard_provisional_3$",
}

# Reflectance bands are resampled bilinearly; categorical QA bands must stay nearest.
DEFAULT_RESAMPLING = {
    "*": "bilinear",
    "oa_fmask": "nearest",
    "fmask": "nearest",
    "oa_s2cloudless_mask": "nearest",
    "oa_nbart_contiguity": "nearest",
}

SCENE_CACHE_SUFFIX = "Scene_Stats"


# ====================================================================================================
# GENERAL UTILITIES
# ====================================================================================================

@contextmanager
def band_index_timer(process_name="Process"):
    """
    Measure and report the execution time of a code block (context manager).

    Args:
        process_name (str, optional): Name used in the console output. Defaults to "Process".

    Yields:
        None
    """
    start_time = time.time()
    start_time_readable = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time))
    print(f"\n--- Starting {process_name} ---")
    print(f"Start time: {start_time_readable}\n")
    try:
        yield
    finally:
        end_time = time.time()
        end_time_readable = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time))
        elapsed = end_time - start_time
        h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
        print(f"\n--- {process_name} Complete ---")
        print("\x1b[94m" + f"Start time: {start_time_readable}" + "\x1b[0m")
        print("\x1b[94m" + f"End time:   {end_time_readable}" + "\x1b[0m")
        if h > 0:
            print("\x1b[92m" + f"Elapsed time: {h}h {m}m {s}s" + "\x1b[0m")
        elif m > 0:
            print("\x1b[92m" + f"Elapsed time: {m}m {s}s" + "\x1b[0m")
        else:
            print("\x1b[92m" + f"Elapsed time: {s}s" + "\x1b[0m")


def safe_name(text) -> str:
    """Return a filesystem-safe version of a name (NaN-safe)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        text = "NA"
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text).strip())
    return re.sub(r"_+", "_", text).strip("_") or "NA"


def environment_report() -> pd.DataFrame:
    """
    Versions of the key packages in the running kernel (logged with every run).

    Returns:
        pd.DataFrame: Package and version.
    """
    import sys
    rows = [{"Package": "python", "Version": sys.version.split()[0]}]
    for pkg in ("datacube", "odc.geo", "odc.stac", "dea_tools", "xarray", "dask", "numpy",
                "pandas", "geopandas", "rasterio", "spyndex", "folium"):
        try:
            mod = __import__(pkg, fromlist=["__version__"])
            rows.append({"Package": pkg, "Version": getattr(mod, "__version__", "installed")})
        except Exception:
            rows.append({"Package": pkg, "Version": "not available"})
    return pd.DataFrame(rows)


# ====================================================================================================
# RUN CONFIGURATION
# ====================================================================================================

@dataclass
class BandIndexConfig:
    """All run settings in one place (built from the notebook's parameter cell)."""

    # ---------------- Polygons ----------------
    polygon_path: str
    polygon_layer: Optional[str] = None                 # GeoPackage layer; None = the only layer
    id_field: Optional[str] = None
    name_field: Optional[str] = "Name"
    type_field: Optional[str] = "Type"

    # ---------------- Sensors, time & indices ----------------
    sensors: tuple = ("landsat", "sentinel2")
    time_ranges: dict = field(default_factory=dict)
    indices: tuple = ("NDVI",)
    s2_nir: str = "broad"

    # ---------------- Grid ----------------
    output_crs: str = "auto"
    resolution: dict = field(default_factory=lambda: dict(NATIVE_RESOLUTION))
    resampling: dict = field(default_factory=lambda: dict(DEFAULT_RESAMPLING))
    all_touched: bool = False

    # ---------------- Products & masking ----------------
    products: dict = field(default_factory=dict)          # sensor -> list; empty = auto-discover
    include_provisional: bool = False
    cloud_mask: dict = field(default_factory=lambda: {"landsat": "fmask", "sentinel2": "fmask"})
    fmask_categories: tuple = ("valid", "snow", "water")
    mask_filters: Optional[list] = None
    mask_contiguity: bool = True
    ls7_slc_off: bool = True
    load_min_gooddata: float = 0.0
    mask_negative: bool = True

    # ---------------- Fractional cover (DEA product; only loaded when FC_* indices are requested) ----------------
    fc_product: str = "ga_ls_fc_3"
    fc_max_unmixing_error: Optional[float] = None     # drop FC pixels with unmixing error above this; None = keep all

    # ---------------- QA & statistics ----------------
    min_valid_fraction: float = 0.5
    min_valid_pixels: int = 5
    percentiles: tuple = (10, 90)

    # ---------------- Temporal outputs ----------------
    temporal_outputs: tuple = (("daily", 1), ("monthly", 1), ("yearly", 1))
    anchor: str = "calendar"
    year_start_month: int = 1
    min_scenes: int = 1

    # ---------------- Performance & output ----------------
    time_block_years: dict = field(default_factory=lambda: {"landsat": 4, "sentinel2": 2})
    # time chunk must stay 1: load_ard builds its cloud mask one scene per chunk, and a larger
    # time chunk on the bands gives "Shapes do not align" errors in recent dask versions
    dask_chunks: dict = field(default_factory=lambda: {"time": 1, "x": 2048, "y": 2048})
    scenes_per_compute: int = 8
    record_platform: bool = True
    output_folder: str = "OUTPUT"
    resume: bool = True

    def cache_signature(self, sensor: str) -> dict:
        """Settings that change the per-scene statistics (cache is reused only if identical)."""
        keys = ("indices", "s2_nir", "output_crs", "all_touched", "include_provisional",
                "fmask_categories", "mask_filters", "mask_contiguity", "ls7_slc_off",
                "load_min_gooddata", "mask_negative", "percentiles", "min_valid_fraction",
                "min_valid_pixels")
        sig = {k: _jsonable(getattr(self, k)) for k in keys}
        if any(str(i).startswith("FC_") for i in self.indices):   # only then, so existing caches stay valid
            sig.update({"fc_product": self.fc_product, "fc_max_unmixing_error": self.fc_max_unmixing_error})
        sig.update({
            "sensor": sensor,
            "time_range": _jsonable(self.time_ranges.get(sensor)),
            "resolution": self.resolution.get(sensor),
            "resampling": _jsonable(self.resampling),
            "cloud_mask": self.cloud_mask.get(sensor),
            "products": _jsonable(self.products.get(sensor)),
        })
        return sig

    def to_json(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_jsonable(asdict(self)), f, indent=2)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ====================================================================================================
# POLYGONS & CRS
# ====================================================================================================

def read_polygons(
    path: Union[str, Path],
    id_field: Optional[str] = None,
    name_field: Optional[str] = "Name",
    type_field: Optional[str] = "Type",
    layer: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """
    Read the study polygons (shapefile or GeoPackage) and add standard identifier columns.

    Invalid geometries are repaired (``make_valid``) and empty geometries dropped. A GeoPackage
    with several layers needs ``layer``; with one layer it is read directly.

    Args:
        path (str | Path): Shapefile (``.shp``) or GeoPackage (``.gpkg``); other OGR formats also work.
        id_field (str, optional): Unique ID column; ``None`` = row number (1-based).
        name_field (str, optional): Name column; missing -> ``Poly_<id>``.
        type_field (str, optional): Type column (e.g. Control / Test); missing -> ``NA``.
        layer (str, optional): Layer name for multi-layer sources (GeoPackage).

    Returns:
        gpd.GeoDataFrame: Original attributes plus ``Poly_ID``, ``Poly_Name``, ``Poly_Type``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Polygon file not found: {path}")
    if path.suffix.lower() == ".gpkg":
        layers = vector_layers(path)
        if layer is None and len(layers) > 1:
            raise ValueError(f"{path.name} has {len(layers)} layers {layers}: set polygons.layer in project_config.yml.")
        if layer is not None and layer not in layers:
            raise ValueError(f"Layer '{layer}' not in {path.name}; available: {layers}.")
    gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError("Polygon file has no CRS. Define it before running.")
    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()

    invalid = ~gdf.geometry.is_valid
    if invalid.any():
        print(f"\x1b[93m⚠️ Repairing {int(invalid.sum())} invalid geometr(y/ies).\x1b[0m")
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].make_valid()

    gdf["Poly_ID"] = gdf[id_field].astype(str) if id_field else [str(i + 1) for i in range(len(gdf))]
    if gdf["Poly_ID"].duplicated().any():
        raise ValueError(f"'{id_field}' is not unique; choose another ID field or None.")
    gdf["Poly_Name"] = (gdf[name_field].astype(str) if name_field in gdf
                        else "Poly_" + gdf["Poly_ID"])
    gdf["Poly_Type"] = gdf[type_field].astype(str) if type_field in gdf else "NA"
    return gdf.reset_index(drop=True)


def vector_layers(path: Union[str, Path]) -> list:
    """Layer names in a vector file (one for a shapefile, one or more for a GeoPackage)."""
    try:
        return list(gpd.list_layers(path)["name"])       # geopandas >= 1.0
    except AttributeError:
        import pyogrio
        return [str(name) for name, _ in pyogrio.list_layers(path)]


def resolve_output_crs(gdf: gpd.GeoDataFrame, output_crs: str = "auto") -> str:
    """
    Output CRS as an ``EPSG:xxxx`` string.

    ``"auto"`` uses the polygon file's CRS when it is projected; a geographic CRS is
    replaced by the UTM zone of the polygons' centroid.

    Args:
        gdf (gpd.GeoDataFrame): Study polygons.
        output_crs (str, optional): ``"auto"`` or an explicit CRS (``"EPSG:32753"``, ``32753``).

    Returns:
        str: ``"EPSG:<code>"``.
    """
    import pyproj

    if output_crs not in (None, "auto"):
        epsg = pyproj.CRS.from_user_input(output_crs).to_epsg()
    elif gdf.crs.is_projected:
        epsg = gdf.crs.to_epsg()
    else:
        epsg = gdf.estimate_utm_crs().to_epsg()
    if epsg is None:
        raise ValueError("Could not resolve an EPSG code; set OUTPUT_CRS explicitly.")
    return f"EPSG:{epsg}"


def polygon_geometry(gdf_row: gpd.GeoDataFrame):
    """
    Datacube geometry for one polygon (``odc.geo`` on datacube >= 1.9, legacy fallback).

    Args:
        gdf_row (gpd.GeoDataFrame): One-row GeoDataFrame.

    Returns:
        Geometry: Polygon geometry with CRS, accepted as ``geopolygon`` by the datacube.
    """
    geom = gdf_row.geometry.iloc[0]
    crs = gdf_row.crs.to_wkt()
    try:
        from odc.geo.geom import Geometry
        return Geometry(geom, crs=crs)
    except ImportError:  # datacube < 1.9
        from datacube.utils.geometry import Geometry
        return Geometry(geom, crs=crs)


def polygon_centroid_lonlat(gdf_row: gpd.GeoDataFrame) -> tuple:
    """Centroid (lon, lat) of a polygon, computed in its own CRS then reprojected."""
    projected = gdf_row if gdf_row.crs.is_projected else gdf_row.to_crs(gdf_row.estimate_utm_crs())
    pt = projected.geometry.centroid.to_crs(4326).iloc[0]
    return float(pt.x), float(pt.y)


# ====================================================================================================
# PRODUCTS
# ====================================================================================================

def discover_products(dc, sensor: str, include_provisional: bool = False, verbose: bool = True) -> list:
    """
    List every DEA Collection 3 ARD product for a sensor that exists in this datacube.

    Patterns are deliberately open (``ga_s2[a-z]m_ard_3``) so new platforms (Sentinel-2C,
    -2D ...) are picked up without editing the code.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        include_provisional (bool, optional): Also include ``*_ard_provisional_3`` products.
        verbose (bool, optional): Print the products found.

    Returns:
        list[str]: Sorted product names.
    """
    try:
        names = [p.name for p in dc.index.products.get_all()]
    except Exception:
        listing = dc.list_products()
        names = list(listing["name"]) if "name" in listing.columns else list(listing.index)
    names = [str(n) for n in names]
    pattern = re.compile(PRODUCT_PATTERNS[sensor])
    found = sorted(n for n in names if pattern.match(n))
    if include_provisional:
        prov = re.compile(PROVISIONAL_PATTERNS[sensor])
        found += sorted(n for n in names if prov.match(n))
    if verbose:
        print(f"🛰️ {SENSOR_LABELS[sensor]} products found: {found if found else 'NONE'}")
    if not found:
        raise RuntimeError(f"No {SENSOR_LABELS[sensor]} ARD products found in this datacube.")
    return found


def product_table(dc, products: list, geopolygon=None, time_range=None) -> pd.DataFrame:
    """
    Dataset count and date span per product for one polygon and time range (audit table).

    Args:
        dc (datacube.Datacube): Active datacube connection.
        products (list[str]): Product names.
        geopolygon (Geometry, optional): Spatial filter.
        time_range (tuple, optional): Temporal filter.

    Returns:
        pd.DataFrame: Product, N_Datasets, First, Last.
    """
    rows = []
    for p in products:
        q = {"product": p}
        if geopolygon is not None:
            q["geopolygon"] = geopolygon
        if time_range is not None:
            q["time"] = time_range
        try:
            dss = dc.find_datasets(**q)
            times = sorted(pd.Timestamp(d.center_time).tz_localize(None) if pd.Timestamp(d.center_time).tzinfo
                           else pd.Timestamp(d.center_time) for d in dss)
            rows.append({"Product": p, "N_Datasets": len(dss),
                         "First": times[0].date() if times else None,
                         "Last": times[-1].date() if times else None})
        except Exception as exc:
            rows.append({"Product": p, "N_Datasets": None, "First": None, "Last": f"error: {exc}"})
    return pd.DataFrame(rows)


def platform_lookup(dc, products: list, geopolygon, time_range, longitude: float) -> pd.Series:
    """
    Platform(s) observed on each solar day (e.g. ``landsat-8``, ``sentinel-2c``).

    Lets sensor transitions (LS5 -> LS7 -> LS8, S2A -> S2C) be checked against breaks in the
    index series. Several platforms on one solar day are joined with ``+``.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        products (list[str]): Product names.
        geopolygon (Geometry): Polygon geometry.
        time_range (tuple): Time range.
        longitude (float): Polygon centroid longitude (solar-day offset).

    Returns:
        pd.Series: Platform label indexed by solar date.
    """
    records = []
    for p in products:
        try:
            for d in dc.find_datasets(product=p, geopolygon=geopolygon, time=time_range):
                t = pd.Timestamp(d.center_time)
                t = t.tz_convert(None) if t.tzinfo else t
                try:
                    plat = d.metadata.platform
                except Exception:
                    plat = p
                records.append((t, str(plat)))
        except Exception as exc:
            print(f"\x1b[93m⚠️ Platform lookup failed for {p}: {exc}\x1b[0m")
    if not records:
        return pd.Series(dtype=str)
    df = pd.DataFrame(records, columns=["time", "platform"])
    df["solar_date"] = (df["time"] + pd.to_timedelta(longitude / 15.0, unit="h")).dt.normalize()
    return df.groupby("solar_date")["platform"].agg(lambda s: "+".join(sorted(set(s))))


# ====================================================================================================
# LOADING
# ====================================================================================================

def time_blocks(time_range: tuple, block_years: Optional[int]) -> list:
    """
    Split a time range into consecutive blocks of ``block_years`` (``None`` = one block).

    Args:
        time_range (tuple): ``(start, end)`` in datacube style (``"YYYY"``, ``"YYYY-MM"`` ...).
        block_years (int, optional): Years per block.

    Returns:
        list[tuple]: ``(start_date, end_date)`` strings, inclusive, covering the full range.
    """
    start, end = range_bounds(time_range)
    if not block_years:
        return [(str(start), str(end))]
    blocks, s = [], pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while s <= end_ts:
        e = min(s + pd.DateOffset(years=int(block_years)) - pd.Timedelta(days=1), end_ts)
        blocks.append((str(s.date()), str(e.date())))
        s = e + pd.Timedelta(days=1)
    return blocks


def pad_blocks(blocks: list, days: int = 1) -> list:
    """
    Widen the first block's start and the last block's end by ``days`` (UTC vs solar-date edges).

    Interior block edges stay contiguous, so every scene is still loaded exactly once.
    """
    if not blocks:
        return blocks
    out = list(blocks)
    out[0] = (str((pd.Timestamp(out[0][0]) - pd.Timedelta(days=days)).date()), out[0][1])
    out[-1] = (out[-1][0], str((pd.Timestamp(out[-1][1]) + pd.Timedelta(days=days)).date()))
    return out


def _filter_kwargs(func, kwargs: dict, verbose: bool = True) -> dict:
    """Keep only keyword arguments the installed function accepts (dea_tools version drift)."""
    params = inspect.signature(func).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        # load_ard forwards **kwargs to dc.load, so only drop known load_ard-only options
        known_ard_only = {"mask_filters", "mask_contiguity", "cloud_mask", "fmask_categories",
                          "ls7_slc_off", "min_gooddata", "verbose"}
        dropped = [k for k in kwargs if k in known_ard_only and k not in params]
    else:
        dropped = [k for k in kwargs if k not in params]
    if dropped and verbose:
        print(f"\x1b[93m⚠️ Installed load_ard does not accept {dropped}; ignoring them.\x1b[0m")
    return {k: v for k, v in kwargs.items() if k not in dropped}


def load_sensor_block(
    dc,
    cfg: BandIndexConfig,
    sensor: str,
    products: list,
    geopolygon,
    time_range: tuple,
    measurements: list,
    output_crs: str,
    verbose: bool = False,
    resolution: Optional[float] = None,
    resampling: Optional[dict] = None,
    indices: Optional[list] = None,
) -> Optional[xr.Dataset]:
    """
    Lazily load one sensor, one polygon, one time block with ``load_ard``.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        cfg (BandIndexConfig): Run settings.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        products (list[str]): Products to combine.
        geopolygon (Geometry): Polygon geometry (bounding box is loaded).
        time_range (tuple): ``(start, end)`` of the block.
        measurements (list[str]): DEA measurement names.
        output_crs (str): ``"EPSG:xxxx"``.
        verbose (bool, optional): Let ``load_ard`` print its progress.
        resolution (float, optional): Pixel size; ``None`` = ``cfg.resolution[sensor]`` (band export
            passes each group's resolution).
        resampling (dict, optional): ``None`` = ``cfg.resampling``.
        indices (list[str], optional): Indices to compute; FC_* indices add the DEA Fractional
            Cover layers (``fc_pv``, ``fc_npv``, ``fc_bs``) on the same grid and dates.

    Returns:
        xr.Dataset | None: Cloud-masked, dask-backed dataset with unique, sorted times;
        ``None`` if no observations were found.
    """
    from dea_tools.datahandling import load_ard

    res = resolution or cfg.resolution.get(sensor, NATIVE_RESOLUTION[sensor])
    kwargs = dict(
        dc=dc,
        products=products,
        measurements=measurements,
        geopolygon=geopolygon,
        time=time_range,
        output_crs=output_crs,
        resolution=(-res, res),
        resampling=resampling or cfg.resampling,
        group_by="solar_day",
        dask_chunks=cfg.dask_chunks,
        cloud_mask=cfg.cloud_mask.get(sensor, "fmask"),
        fmask_categories=list(cfg.fmask_categories),
        mask_filters=cfg.mask_filters,
        mask_contiguity=cfg.mask_contiguity,
        min_gooddata=cfg.load_min_gooddata,
        skip_broken_datasets=True,   # passed through to dc.load: skip unreadable files instead of failing
        verbose=verbose,
    )
    if sensor == "landsat":
        kwargs["ls7_slc_off"] = cfg.ls7_slc_off
    if not cfg.mask_filters:
        kwargs.pop("mask_filters")
    kwargs = _filter_kwargs(load_ard, kwargs, verbose=False)

    try:
        with warnings.catch_warnings():
            # dea_tools >= 0.3: mask_filters act on the cloud mask, so dilation buffers clouds (intended)
            warnings.filterwarnings("ignore", message=".*pixel quality masks are inverted.*")
            ds = load_ard(**kwargs)
    except ValueError as exc:  # load_ard raises when nothing is found
        if "No data" in str(exc) or "no data" in str(exc).lower():
            return None
        raise
    if ds is None or ds.sizes.get("time", 0) == 0:
        return None

    _, first = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=np.sort(first)).sortby("time")
    if indices:
        ds = add_fractional_cover(dc, cfg, ds, indices)
    return ds


def add_fractional_cover(dc, cfg: BandIndexConfig, ds: xr.Dataset, indices) -> xr.Dataset:
    """
    Add DEA Fractional Cover layers to a loaded ARD block.

    Inputs: ARD block from load_ard (time, y, x); index names (only FC_* ones matter)
    Outputs: same dataset plus fc_pv / fc_npv / fc_bs (float32, percent, NaN = no data)
    CRS / units: loaded on the ARD block's own grid (like=ds); percent of the pixel (0-100, may slightly exceed)
    Nodata: product nodata and, if cfg.fc_max_unmixing_error is set, pixels with a larger unmixing
        error become NaN; scenes without an FC dataset are all NaN. The ARD cloud mask is applied
        later in prepare_reflectance.
    Notes: FC scenes are matched to ARD scenes by nearest time within 2 h (both are grouped by solar
        day, so they normally share the timestamp). Landsat only.
    """
    measurements = fc_measurements(indices)
    if not measurements:
        return ds
    from datacube.utils.masking import mask_invalid_data

    t = pd.to_datetime(ds["time"].values)
    time_range = (str((t.min() - pd.Timedelta(days=1)).date()), str((t.max() + pd.Timedelta(days=1)).date()))
    load = measurements + (["ue"] if cfg.fc_max_unmixing_error is not None else [])
    template = ds[list(ds.data_vars)[0]]
    try:
        fc = dc.load(product=cfg.fc_product, measurements=load, like=ds, time=time_range,
                     group_by="solar_day", dask_chunks=cfg.dask_chunks, skip_broken_datasets=True)
    except Exception as exc:
        print(f"\x1b[93m   ⚠️ Fractional cover not loaded ({str(exc)[:120]}); FC_* will be empty.\x1b[0m")
        fc = None
    if fc is None or fc.sizes.get("time", 0) == 0:
        for m in measurements:
            ds[f"fc_{m}"] = xr.full_like(template, np.nan, dtype="float32")
        return ds
    fc = mask_invalid_data(fc).sortby("time")
    _, first = np.unique(fc["time"].values, return_index=True)
    fc = fc.isel(time=np.sort(first))
    fc = fc.reindex(time=ds["time"].values, method="nearest", tolerance=np.timedelta64(2, "h"))
    if cfg.fc_max_unmixing_error is not None:
        fc = fc.where(fc["ue"] <= cfg.fc_max_unmixing_error)
    for m in measurements:
        ds[f"fc_{m}"] = (("time", "y", "x"), fc[m].transpose("time", "y", "x").astype("float32").data)
    return ds


def polygon_mask(gdf_row: gpd.GeoDataFrame, ds: xr.Dataset, all_touched: bool = False) -> xr.DataArray:
    """
    Rasterise one polygon onto the dataset grid.

    Args:
        gdf_row (gpd.GeoDataFrame): One-row GeoDataFrame.
        ds (xr.Dataset): Dataset defining the grid.
        all_touched (bool, optional): Include every pixel the polygon touches (``True``) or only
            pixels whose centre falls inside (``False``, default; avoids edge mixing).

    Returns:
        xr.DataArray: Boolean mask on the ``y``/``x`` grid.
    """
    try:
        from dea_tools.spatial import xr_rasterize
        mask = xr_rasterize(gdf_row, ds, verbose=False, all_touched=all_touched)
        return mask.astype(bool)
    except TypeError:
        from dea_tools.spatial import xr_rasterize
        return xr_rasterize(gdf_row, ds).astype(bool)


# ====================================================================================================
# PIPELINE: ONE POLYGON x ONE SENSOR
# ====================================================================================================

def polygon_folder(cfg: BandIndexConfig, sensor: str, poly) -> Path:
    """``OUTPUT/<Sensor>/<ID>_<Name>`` for one polygon."""
    return (Path(cfg.output_folder) / safe_name(SENSOR_LABELS[sensor])
            / f"{safe_name(poly['Poly_ID'])}_{safe_name(poly['Poly_Name'])}")


def _file_stem(sensor: str, poly) -> str:
    return f"{safe_name(poly['Poly_ID'])}_{safe_name(poly['Poly_Name'])}_{safe_name(SENSOR_LABELS[sensor])}"


def _cache_paths(cfg, sensor, poly):
    folder = polygon_folder(cfg, sensor, poly)
    stem = _file_stem(sensor, poly)
    return folder / f"{stem}_{SCENE_CACHE_SUFFIX}.csv", folder / f"{stem}_{SCENE_CACHE_SUFFIX}.json"


def read_scene_cache(cfg: BandIndexConfig, sensor: str, poly) -> Optional[pd.DataFrame]:
    """Return cached scene statistics if they exist and were made with identical settings."""
    csv_path, meta_path = _cache_paths(cfg, sensor, poly)
    if not (csv_path.exists() and meta_path.exists()):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("signature") != _jsonable(cfg.cache_signature(sensor)):
        return None
    df = pd.read_csv(csv_path, parse_dates=["Datetime_UTC"])
    df["Solar_Date"] = pd.to_datetime(df["Solar_Date"]).dt.date
    return df


def save_scene_caches(cfg: BandIndexConfig, gdf: gpd.GeoDataFrame, results: dict) -> int:
    """
    Write the in-memory scene tables back to their ``*_Scene_Stats.csv`` caches.

    Used after columns are added that do not depend on the imagery settings (e.g. the modelled
    tide), so they survive a kernel restart and are reused on the next run. The settings file
    (``*_Scene_Stats.json``) is not changed, so the cache stays valid.

    Returns:
        int: Number of cache files written.
    """
    names = dict(zip(gdf["Poly_ID"], gdf["Poly_Name"]))
    n = 0
    for (sensor, pid), df in results["scenes"].items():
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        csv_path, meta_path = _cache_paths(cfg, sensor, {"Poly_ID": pid, "Poly_Name": names[pid]})
        if not meta_path.exists():      # never write a cache without its settings file
            continue
        df.to_csv(csv_path, index=False)
        n += 1
    return n


def _compute_scenes(ds: xr.Dataset, t0: int, step: int, retries: int = 2) -> tuple:
    """
    Pull scenes ``t0 .. t0+step`` into memory. If the group fails (e.g. a corrupt or truncated
    file on S3), retry scene by scene and skip only the scenes that still cannot be read.

    Returns:
        tuple: (dataset or None, list of skipped scene timestamps as strings)
    """
    try:
        return ds.isel(time=slice(t0, t0 + step)).compute(), []
    except Exception:
        pass
    good, skipped = [], []
    for k in range(t0, min(t0 + step, ds.sizes["time"])):
        one = None
        for _ in range(retries + 1):
            try:
                one = ds.isel(time=slice(k, k + 1)).compute()
                break
            except Exception as exc:
                err = exc
                time.sleep(2)
        if one is None:
            ts = str(pd.Timestamp(ds["time"].values[k]))[:19]
            skipped.append(ts)
            print(f"\x1b[93m   ⚠️ Skipped unreadable scene {ts}: {str(err)[:120]}\x1b[0m")
        else:
            good.append(one)
    return (xr.concat(good, dim="time") if good else None), skipped


def run_polygon_sensor(
    dc,
    cfg: BandIndexConfig,
    gdf: gpd.GeoDataFrame,
    row_idx: int,
    sensor: str,
    products: list,
    output_crs: str,
) -> dict:
    """
    Load, mask, compute indices and per-scene statistics for one polygon and one sensor.

    The record is processed in time blocks; each block is computed before the next is
    loaded, so peak memory is one block's polygon bounding box, not the whole series.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        cfg (BandIndexConfig): Run settings.
        gdf (gpd.GeoDataFrame): All polygons (from :func:`read_polygons`).
        row_idx (int): Row of the polygon to process.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        products (list[str]): Products for this sensor.
        output_crs (str): ``"EPSG:xxxx"``.

    Returns:
        dict: ``scene_df`` (tidy per-scene table, QA-failed scenes included), ``status``,
        ``n_scenes``, ``n_pixels``, ``seconds``, ``message``.
    """
    t0 = time.time()
    poly = gdf.iloc[row_idx]
    gdf_row = gdf.iloc[[row_idx]].to_crs(output_crs)
    label = f"{SENSOR_LABELS[sensor]} | {poly['Poly_ID']} {poly['Poly_Name']} ({poly['Poly_Type']})"

    if cfg.resume:
        cached = read_scene_cache(cfg, sensor, poly)
        if cached is not None:
            print(f"♻️  {label}: using cached scene statistics ({cached['Datetime_UTC'].nunique()} scenes)")
            return {"scene_df": cached, "status": "cached", "n_scenes": cached["Datetime_UTC"].nunique(),
                    "n_pass": cached.loc[cached["Passes_QA"], "Datetime_UTC"].nunique(),
                    "n_pixels": int(cached["N_Total"].iloc[0]) if len(cached) else 0,
                    "seconds": time.time() - t0, "message": ""}

    indices = resolve_indices(list(cfg.indices), sensor, verbose=False)
    measurements = required_measurements(indices, sensor, s2_nir=cfg.s2_nir)
    geopolygon = polygon_geometry(gdf_row)
    lon, _ = polygon_centroid_lonlat(gdf_row)
    time_range = cfg.time_ranges[sensor]

    platforms = None
    if cfg.record_platform:
        platforms = platform_lookup(dc, products, geopolygon, time_range, lon)

    frames, n_pixels = [], 0
    skipped_all = []
    # Loads are by UTC but scenes are assigned by solar date (UTC+10 here): pad the range ends by a
    # day so a scene late on the UTC day before the start is not lost; out-of-range solar dates
    # are dropped after the statistics are computed
    blocks = pad_blocks(time_blocks(time_range, cfg.time_block_years.get(sensor)))
    print(f"🛰️ {label}: {len(blocks)} time block(s), bands {measurements}")

    for b_start, b_end in blocks:
        ds = load_sensor_block(dc, cfg, sensor, products, geopolygon, (b_start, b_end),
                               measurements, output_crs, indices=indices)
        if ds is None:
            print(f"   {b_start} → {b_end}: no observations")
            continue
        mask = polygon_mask(gdf_row, ds, all_touched=cfg.all_touched)

        # Dask is used only for the load + cloud mask; each small group of scenes is pulled
        # into memory and every later step (indices, polygon pixels, statistics) runs in
        # NumPy. This avoids chunk-alignment failures in recent dask versions when stacked /
        # fancy-indexed arrays from 10 m and 20 m bands are combined.
        step = max(1, int(cfg.scenes_per_compute))
        stats_parts = []
        for i0 in range(0, ds.sizes["time"], step):
            sub, skipped = _compute_scenes(ds, i0, step)
            skipped_all.extend(skipped)
            if sub is None:
                continue
            refl = prepare_reflectance(sub, sensor, s2_nir=cfg.s2_nir, mask_negative=cfg.mask_negative)
            idx_ds = compute_indices(refl, indices)
            pixels = select_polygon_pixels(idx_ds, mask)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN (fully cloudy) scenes
                stats_parts.append(scene_statistics(pixels, percentiles=cfg.percentiles))
            del sub, refl, idx_ds, pixels
        if not stats_parts:
            print(f"   {b_start} → {b_end}: no readable scenes")
            continue
        stats = xr.concat(stats_parts, dim="time")
        stats.attrs["n_total"] = stats_parts[0].attrs["n_total"]
        n_pixels = int(stats.attrs["n_total"])
        frame = scene_stats_to_frame(stats, longitude=lon,
                                     min_valid_fraction=cfg.min_valid_fraction,
                                     min_valid_pixels=cfg.min_valid_pixels,
                                     platforms=platforms)
        frame = within_range(frame, time_range)
        frames.append(frame)
        n_pass = frame.loc[frame["Passes_QA"], "Datetime_UTC"].nunique()
        print(f"   {b_start} → {b_end}: {ds.sizes['time']} scenes, {n_pass} pass polygon QA "
              f"({n_pixels} pixels in polygon)")
        del ds, stats, stats_parts

    if skipped_all:
        print(f"\x1b[93m   ⚠️ {label}: {len(skipped_all)} unreadable scene(s) skipped: {', '.join(skipped_all)}\x1b[0m")

    if not frames:
        return {"scene_df": pd.DataFrame(), "status": "no_data", "n_scenes": 0, "n_pixels": 0,
                "seconds": time.time() - t0, "message": "no observations in time range"}

    scene_df = pd.concat(frames, ignore_index=True).sort_values(["Index", "Datetime_UTC"])
    scene_df = scene_df.drop_duplicates(["Index", "Datetime_UTC"]).reset_index(drop=True)

    # Cache with its settings so later runs can skip the load
    csv_path, meta_path = _cache_paths(cfg, sensor, poly)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    scene_df.to_csv(csv_path, index=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"signature": _jsonable(cfg.cache_signature(sensor)),
                   "products_used": products, "output_crs": output_crs,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)

    message = ""
    if n_pixels < cfg.min_valid_pixels:
        message = (f"polygon holds {n_pixels} pixel(s) < MIN_VALID_PIXELS ({cfg.min_valid_pixels}): "
                   "no scene can pass QA - use ALL_TOUCHED, a finer resolution or a lower threshold")
        print(f"\x1b[93m⚠️ {label}: {message}\x1b[0m")
    n_pass = scene_df.loc[scene_df["Passes_QA"], "Datetime_UTC"].nunique()
    return {"scene_df": scene_df, "status": "ok", "n_scenes": scene_df["Datetime_UTC"].nunique(),
            "n_pass": n_pass, "n_pixels": n_pixels, "seconds": time.time() - t0, "message": message}


# ====================================================================================================
# PIPELINE: ALL POLYGONS x ALL SENSORS
# ====================================================================================================

def run_all(dc, cfg: BandIndexConfig, gdf: gpd.GeoDataFrame, polygon_rows=None) -> dict:
    """
    Run every selected polygon for every sensor; failures are logged and skipped.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        cfg (BandIndexConfig): Run settings.
        gdf (gpd.GeoDataFrame): Polygons from :func:`read_polygons`.
        polygon_rows (list[int], optional): Row positions to run; ``None`` = all.

    Returns:
        dict: ``"scenes"`` -> ``{(sensor, Poly_ID): scene_df}`` and ``"log"`` -> run log table.
    """
    out_root = Path(cfg.output_folder)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out_root / "Run_Config.json")
    environment_report().to_csv(out_root / "Run_Environment.csv", index=False)

    output_crs = resolve_output_crs(gdf, cfg.output_crs)
    rows = list(range(len(gdf))) if polygon_rows is None else list(polygon_rows)
    results, log = {}, []

    for sensor in cfg.sensors:
        products = cfg.products.get(sensor) or discover_products(dc, sensor, cfg.include_provisional)
        cfg.products[sensor] = products
        for i in rows:
            poly = gdf.iloc[i]
            try:
                res = run_polygon_sensor(dc, cfg, gdf, i, sensor, products, output_crs)
            except Exception as exc:
                traceback.print_exc()
                res = {"scene_df": pd.DataFrame(), "status": "error", "n_scenes": 0,
                       "n_pixels": 0, "seconds": 0.0, "message": repr(exc)}
                print(f"\x1b[91m❌ {SENSOR_LABELS[sensor]} | {poly['Poly_ID']}: {exc}\x1b[0m")
            results[(sensor, poly["Poly_ID"])] = res["scene_df"]
            log.append({
                "Sensor": SENSOR_LABELS[sensor], "Poly_ID": poly["Poly_ID"],
                "Poly_Name": poly["Poly_Name"], "Poly_Type": poly["Poly_Type"],
                "Status": res["status"], "N_Scenes": res["n_scenes"], "N_Scenes_Pass_QA": res.get("n_pass", 0),
                "N_Pixels_In_Polygon": res["n_pixels"], "Seconds": round(res["seconds"], 1),
                "Products": ", ".join(products), "Output_CRS": output_crs,
                "Time_Range": " to ".join(map(str, cfg.time_ranges[sensor])),
                "Message": res["message"],
            })
            pd.DataFrame(log).to_csv(out_root / "Run_Log.csv", index=False)

    return {"scenes": results, "log": pd.DataFrame(log)}


def export_temporal_outputs(cfg: BandIndexConfig, gdf: gpd.GeoDataFrame, results: dict,
                            suffix: str = "") -> pd.DataFrame:
    """
    Aggregate scene statistics to every requested time step and write the CSVs.

    Written per polygon x sensor x step:
    ``OUTPUT/<Sensor>/<ID>_<Name>/per_index/<ID>_<Name>_<Sensor>_<INDEX>_<Step><suffix>.csv``

    and one combined long table per sensor x step:
    ``OUTPUT/<Sensor>/All_Polygons_<Sensor>_<Step><suffix>.csv``.

    Args:
        cfg (BandIndexConfig): Run settings (``temporal_outputs`` may be a per-sensor dict).
        gdf (gpd.GeoDataFrame): Polygons.
        results (dict): Output of :func:`run_all` or :func:`clean_all`.
        suffix (str, optional): Appended to the step label, e.g. ``"_Clean"``.

    Returns:
        pd.DataFrame: Inventory of files written (sensor, polygon, step, rows, path).
    """
    polys = gdf.set_index("Poly_ID")
    inventory = []
    for sensor in cfg.sensors:
        label_sensor = SENSOR_LABELS[sensor]
        for step, n in steps_for(cfg.temporal_outputs, sensor):
            lab = step_label(step, n) + suffix
            combined = []
            for (s, pid), scene_df in results["scenes"].items():
                if s != sensor or not isinstance(scene_df, pd.DataFrame) or scene_df.empty:
                    continue
                poly = polys.loc[pid]
                agg = aggregate_scene_stats(
                    scene_df, step, n=n, anchor=cfg.anchor,
                    year_start_month=cfg.year_start_month,
                    time_range=cfg.time_ranges[sensor], min_scenes=cfg.min_scenes,
                )
                agg = add_identifiers(agg, pid, poly["Poly_Name"], poly["Poly_Type"], label_sensor)
                folder = polygon_folder(cfg, sensor, {"Poly_ID": pid, "Poly_Name": poly["Poly_Name"]}) / "per_index"
                stem = _file_stem(sensor, {"Poly_ID": pid, "Poly_Name": poly["Poly_Name"]})
                for path, n_rows in export_per_index(agg, folder, stem, lab):
                    inventory.append({"Sensor": label_sensor, "Poly_ID": pid, "Step": lab,
                                      "Rows": n_rows, "Path": str(path)})
                combined.append(agg)
            if combined:
                all_df = pd.concat(combined, ignore_index=True)
                path = (Path(cfg.output_folder) / safe_name(label_sensor)
                        / f"All_Polygons_{safe_name(label_sensor)}_{lab}.csv")
                path.parent.mkdir(parents=True, exist_ok=True)
                all_df.to_csv(path, index=False)
                inventory.append({"Sensor": label_sensor, "Poly_ID": "ALL", "Step": lab,
                                  "Rows": len(all_df), "Path": str(path)})
    inv = pd.DataFrame(inventory)
    if not inv.empty:
        inv.to_csv(Path(cfg.output_folder) / f"Output_Inventory{suffix}.csv", index=False)
    return inv


def clean_all(cfg: BandIndexConfig, gdf: gpd.GeoDataFrame, results: dict, ccfg_by_sensor: dict,
              tide: Optional[pd.Series] = None) -> dict:
    """
    Scene clean-up (missed cloud, outliers, high tide, platform offsets) on the run's scene tables.

    Runs on the in-memory / cached scene statistics only, so it takes seconds and never reloads
    imagery. Written per polygon: ``<ID>_<Name>/<stem>_Scene_Stats_Clean.csv`` (every scene x index
    with ``Passes_Polygon_QA``, ``Tide_m_LAT``, ``Robust_Z``, ``Drop_Reason``, ``Keep``,
    ``Platform_Offset``); per sensor: ``Cleaning_Summary_<Sensor>.csv``,
    ``Platform_Offsets_<Sensor>.csv`` (per polygon), ``Platform_Offsets_Applied_<Sensor>.csv`` and
    ``Cleaning_Config_<Sensor>.json``. ``p210`` reads the clean scene tables to choose its scenes.

    Args:
        cfg (BandIndexConfig): Run settings.
        gdf (gpd.GeoDataFrame): Polygons.
        results (dict): Output of :func:`run_all`.
        ccfg_by_sensor (dict): ``{sensor: CleaningConfig}``.
        tide (pd.Series, optional): Gauge level indexed by UTC (``read_tide_record``).

    Returns:
        dict: Same layout as :func:`run_all` (``"scenes"`` -> ``{(sensor, Poly_ID): clean table}``,
        ``Passes_QA`` = final keep decision) plus ``"summary"``, ``"offsets"`` and
        ``"offsets_applied"`` per sensor.
    """
    from band_index_cleaning_utility import clean_scene_tables

    polys = gdf.set_index("Poly_ID")
    out = {"scenes": {}, "summary": {}, "offsets": {}, "offsets_applied": {}}
    for sensor in cfg.sensors:
        label = SENSOR_LABELS[sensor]
        ccfg = ccfg_by_sensor[sensor]
        raw = {pid: df for (s, pid), df in results["scenes"].items()
               if s == sensor and isinstance(df, pd.DataFrame) and not df.empty}
        if not raw:
            continue
        core = clean_scene_tables(raw, ccfg, label, tide=tide)
        root = Path(cfg.output_folder) / safe_name(label)
        root.mkdir(parents=True, exist_ok=True)
        for pid, clean in core["scenes"].items():
            poly = {"Poly_ID": pid, "Poly_Name": polys.loc[pid, "Poly_Name"]}
            path = polygon_folder(cfg, sensor, poly) / f"{_file_stem(sensor, poly)}_{SCENE_CACHE_SUFFIX}_Clean.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            write = clean.copy()
            write["Solar_Date"] = write["Solar_Date"].dt.date
            write.to_csv(path, index=False)
            out["scenes"][(sensor, pid)] = clean
        summary = core["summary"]
        summary.insert(2, "Poly_Name", summary["Poly_ID"].map(polys["Poly_Name"]))
        summary.to_csv(root / f"Cleaning_Summary_{safe_name(label)}.csv", index=False)
        core["offsets"].to_csv(root / f"Platform_Offsets_{safe_name(label)}.csv", index=False)
        if not core["offsets_applied"].empty:
            core["offsets_applied"].to_csv(root / f"Platform_Offsets_Applied_{safe_name(label)}.csv", index=False)
        if not core["regional"].empty:
            reg = core["regional"].sort_values("Solar_Date").copy()
            reg["Solar_Date"] = pd.to_datetime(reg["Solar_Date"]).dt.date
            reg.to_csv(root / f"Regional_Drops_{safe_name(label)}.csv", index=False)
        ccfg.to_json(root / f"Cleaning_Config_{safe_name(label)}.json")
        out["summary"][sensor] = summary
        out["offsets"][sensor] = core["offsets"]
        out["offsets_applied"][sensor] = core["offsets_applied"]
    return out


def read_clean_scenes(cfg: BandIndexConfig, sensor: str, poly) -> Optional[pd.DataFrame]:
    """Clean scene table written by :func:`clean_all` for one polygon (``None`` if absent)."""
    path = (polygon_folder(cfg, sensor, poly)
            / f"{_file_stem(sensor, poly)}_{SCENE_CACHE_SUFFIX}_Clean.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["Datetime_UTC"])
    df["Solar_Date"] = pd.to_datetime(df["Solar_Date"]).dt.date
    df["Keep"] = df["Keep"].astype(str).str.lower().isin(["true", "1"])
    return df


def load_preview_scenes(
    dc,
    cfg: BandIndexConfig,
    gdf: gpd.GeoDataFrame,
    row_idx: int,
    sensor: str,
    dates: list,
    products: list,
    output_crs: str,
    indices: Optional[list] = None,
) -> Optional[xr.Dataset]:
    """
    Load a handful of dates (RGB + index bands) for visual QA of one polygon.

    Args:
        dc (datacube.Datacube): Active datacube connection.
        cfg (BandIndexConfig): Run settings.
        gdf (gpd.GeoDataFrame): Polygons.
        row_idx (int): Row of the polygon.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        dates (list): Solar dates (``datetime.date`` or strings) to load.
        products (list[str]): Products for this sensor.
        output_crs (str): ``"EPSG:xxxx"``.
        indices (list[str], optional): Indices to add; default = ``cfg.indices``.

    Returns:
        xr.Dataset | None: Computed reflectance (0-1, generic names), indices and a ``mask`` variable.
    """
    indices = resolve_indices(list(indices or cfg.indices), sensor, verbose=False)
    measurements = required_measurements(indices, sensor, s2_nir=cfg.s2_nir, include_rgb=True)
    gdf_row = gdf.iloc[[row_idx]].to_crs(output_crs)
    geopolygon = polygon_geometry(gdf_row)

    parts = []
    for d in dates:
        d = pd.Timestamp(d)
        win = (str((d - pd.Timedelta(days=1)).date()), str((d + pd.Timedelta(days=1)).date()))
        ds = load_sensor_block(dc, cfg, sensor, products, geopolygon, win, measurements, output_crs,
                               indices=indices)
        if ds is not None:
            parts.append(ds)
    if not parts:
        return None
    ds = xr.concat(parts, dim="time").sortby("time")
    _, first = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=np.sort(first))

    # Keep one scene per requested solar day: the closest acquisition within the +/- 1 day
    # window (the window can also catch a neighbouring overpass)
    lon, _ = polygon_centroid_lonlat(gdf_row)
    solar = pd.to_datetime(ds["time"].values) + pd.to_timedelta(lon / 15.0, unit="h")
    keep = []
    for d in dates:
        gap = np.abs((solar - (pd.Timestamp(d) + pd.Timedelta(hours=12))).total_seconds())
        j = int(np.argmin(gap))
        if gap[j] <= 1.5 * 86400 and j not in keep:
            keep.append(j)
    if not keep:
        return None
    ds = ds.isel(time=sorted(keep)).compute()

    refl = prepare_reflectance(ds, sensor, s2_nir=cfg.s2_nir, mask_negative=cfg.mask_negative)
    out = xr.merge([refl, compute_indices(refl, indices)])
    out["mask"] = polygon_mask(gdf_row, ds, all_touched=cfg.all_touched)
    return out
