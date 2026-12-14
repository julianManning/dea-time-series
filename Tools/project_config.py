"""
Project Settings Loader

Reads `project_config.yml` (repo root): every setting that changes the outputs of p200 and p210,
and turns it into the keyword arguments of the run objects (`BandIndexConfig`, `CleaningConfig`,
`CompositeConfig`), so both notebooks build them the same way. Figure picks stay in the notebooks.

Author: Julian Manning
Created: December 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
from pathlib import Path
from typing import Union

# ---------------- Data Handling ----------------
import yaml

# ---------------- Local ----------------
from band_index_stats_utility import steps_for

REQUIRED_SECTIONS = ("run", "polygons", "time_ranges", "indices", "s2_nir", "grid", "loading", "scene_qa",
                     "temporal", "tide", "clean_up", "composites", "band_export", "performance", "output_folder")


def load_project(path: Union[str, Path] = "project_config.yml") -> dict:
    """
    Read the project settings.

    Inputs: path to project_config.yml (relative to the notebook folder = repo root)
    Outputs: dict of settings; time ranges, mask filters and percentiles as tuples (the form Tools/ expects);
        a relative ``polygons.path`` resolved against the folder holding the YAML (the repo root, whatever it is called)
    Notes: YAML has no tuples; converting here keeps the p200 scene-cache signatures unchanged.
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must hold a mapping of settings at the top level.")
    missing = [k for k in REQUIRED_SECTIONS if k not in cfg]
    if missing:
        raise KeyError(f"{path} is missing section(s) {missing}.")
    cfg["time_ranges"] = {s: tuple(v) for s, v in cfg["time_ranges"].items()}
    filters = cfg["loading"].get("mask_filters")
    cfg["loading"]["mask_filters"] = [tuple(f) for f in filters] if filters else None
    cfg["scene_qa"]["percentiles"] = tuple(cfg["scene_qa"]["percentiles"])
    poly_path = Path(cfg["polygons"]["path"])
    cfg["polygons"]["path"] = str(poly_path if poly_path.is_absolute() else (path.parent / poly_path).resolve())
    return cfg


def band_index_settings(P: dict) -> dict:
    """Keyword arguments for ``BandIndexConfig`` (shared by p200 and p210)."""
    return dict(
        polygon_path=P["polygons"]["path"], polygon_layer=P["polygons"].get("layer"), id_field=P["polygons"]["id_field"],
        name_field=P["polygons"]["name_field"], type_field=P["polygons"]["type_field"],
        sensors=list(P["run"]["sensors"]), time_ranges=P["time_ranges"],
        indices=tuple(P["indices"]), s2_nir=P["s2_nir"],
        output_crs=P["grid"]["output_crs"], resolution=P["grid"]["resolution"], all_touched=P["grid"]["all_touched"],
        cloud_mask=P["loading"]["cloud_mask"], fmask_categories=tuple(P["loading"]["fmask_categories"]),
        mask_filters=P["loading"]["mask_filters"], ls7_slc_off=P["loading"]["ls7_slc_off"],
        min_valid_fraction=P["scene_qa"]["min_valid_fraction"], min_valid_pixels=P["scene_qa"]["min_valid_pixels"],
        percentiles=P["scene_qa"]["percentiles"],
        temporal_outputs=P["temporal"]["outputs"], anchor=P["temporal"]["anchor"],
        year_start_month=P["temporal"]["year_start_month"], min_scenes=P["temporal"]["min_scenes"],
        fc_product=P.get("fractional_cover", {}).get("product", "ga_ls_fc_3"),
        fc_max_unmixing_error=P.get("fractional_cover", {}).get("max_unmixing_error"),
        time_block_years=P["performance"]["time_block_years"], output_folder=str(P["output_folder"]),
        resume=P["performance"]["resume"],
    )


def cleaning_settings(P: dict, sensor: str) -> dict:
    """Keyword arguments for ``CleaningConfig`` of one sensor (p200)."""
    c, t = P["clean_up"], P["tide"]
    return dict(
        reference_index=c["reference_index"], low_value_threshold=c["low_value_threshold"],
        outlier_window_days=c["outlier_window_days"], outlier_z=c["outlier_z"],
        outlier_min_neighbours=c["outlier_min_neighbours"], regional_drop=c["regional_drop"],
        regional_min_sites=c["regional_min_sites"], regional_window_days=c["regional_window_days"],
        tide_model_max_m_msl=t["filter_max_m_msl"] if t["model_tides"] else None,
        tide_model_max_by_polygon={str(k): v for k, v in (t["filter_by_polygon"] or {}).items()},
        temporal_outputs=tuple(steps_for(P["temporal"]["outputs"], sensor)), anchor=P["temporal"]["anchor"],
        year_start_month=P["temporal"]["year_start_month"],
        apply_platform_offsets=c["apply_platform_offsets"][sensor], reference_platform=c["reference_platform"][sensor],
        offset_scope=c["offset_scope"],
    )


def composite_settings(P: dict) -> dict:
    """Keyword arguments for ``CompositeConfig`` (p210), including the band export."""
    c, b = P["composites"], P["band_export"]
    return dict(
        steps=c["steps"], stats=tuple(c["stats"]), indices=tuple(c["indices"]) if c["indices"] else None,
        scene_source=c["scene_source"], apply_platform_offsets=c["apply_platform_offsets"],
        scene_min_valid_fraction=c["scene_min_valid_fraction"], min_obs_per_pixel=c["min_obs_per_pixel"],
        clip_to_polygon=c["clip_to_polygon"], write_count=c["write_count"], overwrite=c["overwrite"],
        max_memory_gb=P["performance"]["max_memory_gb"], scenes_per_compute=P["performance"]["scenes_per_compute"],
        bands=bool(b.get("enabled", False)), band_resolution=b.get("resolution") or {},
        band_extras=tuple(b.get("landsat_extras") or ()), band_resampling=b.get("resampling", "average"),
    )
