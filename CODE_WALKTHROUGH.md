# 🧭 Code Walkthrough: dea-time-series

A reading guide to the code, in the order it runs. For each notebook it lists what it reads, what it writes, and the `Tools/` functions it calls, in the order they are first called. Indented lines are the helpers each function calls inside its module.

**How to use it:** open the notebook and its `Tools/` module side by side, and follow the numbered steps. The markdown cells in each notebook explain *why*; this guide shows *where the code is*.

---

## 1. The big picture

```mermaid
flowchart LR
    Y[project_config.yml] --> P0
    P0[p000 setup] --> P20[p200 time series]
    P20 -->|Scene_Stats_Clean.csv| P21[p210 composites]
    P21 -->|OUTPUT folder| P90[p900 zip]
    P90 -->|OUTPUT_date.zip downloaded| P91[p910 delete output]
```

| Step | Notebook | In one line | Main module |
| :--- | :--- | :--- | :--- |
| 0 | `p000_setup__environment` | Versions, settings, DEA band audit, index engine smoke test | `band_index_catalogue_utility.py` |
| 1 | `p200_analysis__band_index_time_series` | Per-polygon index statistics per scene, clean-up, period CSVs | `band_index_helper_utility.py` |
| 2 | `p210_analysis__band_index_composites` | Per-pixel index composites (and optional band export) from the scenes p200 kept | `band_index_composite_utility.py` |
| 3 | `p900_utility__zip_output` | Zip `OUTPUT/` for download | inline |
| 4 | `p910_utility__delete_output` | Delete `OUTPUT/` (dry run by default) | inline |

---

## 2. Start here: the shared foundation

Every notebook begins with the same call. Read this first; everything else depends on it.

**`project_config.py`**
1. `load_project()` → reads `project_config.yml` (every setting that changes outputs: `run`, `polygons`, `time_ranges`, `indices`, `grid`, `loading`, `scene_qa`, `temporal`, `tide`, `clean_up`, `composites`, `band_export`, `performance`, `output_folder`) and returns a dict `P`.
2. `band_index_settings(P)`, `cleaning_settings(P, sensor)`, `composite_settings(P)` → keyword arguments for `BandIndexConfig`, `CleaningConfig`, `CompositeConfig`, so p200 and p210 build them the same way. Later cells read `cfg.*`, `ccfg.*` or `P[...]`.
3. Time ranges, mask filters and percentiles come back as tuples, so the p200 scene caches keep the same settings signature.

**`band_index_catalogue_utility.py`**: the index and band registry. `INDEX_CATALOGUE` (tested formulas) is primary; any other index name is computed with spyndex (`index_source()`, `spyndex_params()`). `BAND_CATALOGUE` labels every DEA ARD band for the band export.

💡 Every setting comes from `project_config.yml`. The notebooks only set figure picks (`QA_*`, `PLOT_INDEX`, `QL_*`, `SHOW_SPYNDEX`) next to their plots.

---

## 3. Notebook by notebook

### p000 🧰 Setup & environment check
**Reads:** `project_config.yml`, datacube catalogue (no imagery) · **Writes:** nothing

1. `band_index_helper_utility.environment_report()` — package versions, including `spyndex`
2. `project_config.load_project()` — reads `project_config.yml`
3. `band_index_helper_utility.discover_products()` — ARD products per sensor, audited against `BAND_CATALOGUE`
4. `band_index_stats_utility.compute_indices()` — **catalogue first, spyndex fallback**: NDVI and GLI against hand formulas
   - `index_source()`, `spyndex_params()`

---

### p200 📊 Band index time series
**Reads:** `project_config.yml`, study polygons, DEA Collection 3 ARD · **Writes:** `OUTPUT/FIGs/Figure_01_ROI_Preview.html`, `OUTPUT/<Sensor>/<ID>_<Name>/<ID>_<Name>_<Sensor>_Scene_Stats.csv` (cache), `.../clean/<stem>_Scene_Stats_Clean.csv`, `.../per_index/*.csv`, `OUTPUT/<Sensor>/All_Polygons_<Sensor>_<Step>_Clean.csv`, `OUTPUT/Run_Config.json`, `Run_Log.csv`, `Output_Inventory_Clean.csv`, `OUTPUT/FIGs/`

1. `project_config.load_project()`, `band_index_settings()`, `cleaning_settings()` — every setting from `project_config.yml`, built into `BandIndexConfig` and one `CleaningConfig` per sensor
2. `band_index_catalogue_utility.catalogue_table()` — tested catalogue (optionally every spyndex fallback index)
   - `index_info()`, `index_bands()`, `index_sensors()`
3. `band_index_helper_utility.read_polygons()` — read the shapefile or GeoPackage layer, repair, add `Poly_ID`, `Poly_Name`, `Poly_Type`
   - `vector_layers()` (GeoPackage layer check)
4. `band_index_plot_utility.preview_roi_map()` — interactive ROI map on switchable basemaps → `Figure_01_ROI_Preview.html`
5. `band_index_helper_utility.discover_products()` — every `ga_ls*_ard_3` / `ga_s2*m_ard_3` product
6. `band_index_catalogue_utility.resolve_indices()`, `required_measurements()` — indices per sensor and the only bands loaded
7. **`band_index_helper_utility.run_all()`** — sensors × polygons × time blocks → per-scene polygon statistics (cached)
   - `run_polygon_sensor()` → `load_sensor_block()`, `prepare_reflectance()`, `compute_indices()`, `polygon_mask()`, `scene_statistics()`
8. `band_index_tide_utility.tag_scene_tides()` — modelled tide at each scene time (`MODEL_TIDES`)
9. **`band_index_helper_utility.clean_all()`** — missed cloud, outliers, optional tide filter, platform offsets → `*_Scene_Stats_Clean.csv`
   - `clean_scene_tables()`
10. `band_index_helper_utility.export_temporal_outputs()` — daily / n-monthly / n-yearly CSVs
   - `aggregate_scene_stats()`, `export_per_index()`
11. `band_index_helper_utility.load_preview_scenes()` and `band_index_plot_utility.plot_*()` — QA previews and time-series figures

---

### p210 🧩 Band index composites and band export
**Reads:** `project_config.yml`, study polygons, DEA Collection 3 ARD, `<stem>_Scene_Stats_Clean.csv` from p200 (`SCENE_SOURCE = "clean"`) · **Writes:** `OUTPUT/<Sensor>/<ID>_<Name>/composites/<INDEX>/*.tif`, `.../Valid_Count/*.tif`, `.../BANDS/<group>/*.tif` + `.json` (band export), `OUTPUT/Composite_Inventory.csv`, `Composite_Config.csv`

1. `project_config.load_project()`, `band_index_settings()`, `composite_settings()` — the same `BandIndexConfig` as p200, plus `CompositeConfig` (composites, band export)
2. `band_index_catalogue_utility.band_groups()` — the band files that will be written (band export on)
3. `band_index_helper_utility.read_polygons()`, `band_index_composite_utility.plan_periods()`, `band_index_plot_utility.preview_roi_map()` — output size per polygon and the interactive ROI map
4. `band_index_helper_utility.discover_products()` — ARD products per sensor
5. **`band_index_composite_utility.run_composites()`** — polygons × sensors; inventory CSV
   - `composite_polygon_sensor()` → `scene_plan()`, `plan_periods()`, `group_periods()`, `load_sensor_block()`, `prepare_reflectance()`, `compute_indices()`, `write_geotiff()`
   - **`band_composites_polygon_sensor()`** (only with `band_export.enabled: true`; off in this project) → `band_groups()`, `load_sensor_block()` at each group's resolution, `write_geotiff()` multi-band + JSON sidecar
6. `band_index_composite_utility.plot_composite_grid()` — quick-look grid read back from the GeoTIFFs

---

### p900 📦 Zip output
**Reads:** `OUTPUT/` (`output_folder` in `project_config.yml`) · **Writes:** `OUTPUT_<YYYYMMDD_HHMM>.zip` next to `OUTPUT/`

1. `project_config.load_project()` — `output_folder` to archive; the zip, check and download link are inline code

---

### p910 🗑️ Delete output
**Reads:** `OUTPUT/` (`output_folder` in `project_config.yml`) · **Writes:** deletes `OUTPUT/` when `CONFIRM_DELETE = True` (default dry run)

1. `project_config.load_project()` — `output_folder` to delete; the size check and delete are inline code

---

## 4. Module index

| Module | Role | Used by |
| :--- | :--- | :--- |
| `project_config.py` | Reads `project_config.yml`; builds the run-object settings | p000, p200, p210, p900, p910 |
| `band_index_catalogue_utility.py` | Index catalogue + spyndex fallback, sensor band maps, band catalogue and band groups | p000, p200, p210 |
| `band_index_helper_utility.py` | Run config, polygons, product discovery, loading, run loop, export | p000, p200, p210 |
| `band_index_stats_utility.py` | Reflectance scaling, index computation, polygon statistics, period aggregation | p000, p200, p210 |
| `band_index_cleaning_utility.py` | Scene clean-up: missed cloud, outliers, tide filter, platform offsets | p200 |
| `band_index_tide_utility.py` | Modelled tide at scene times, tide coverage | p200 |
| `band_index_plot_utility.py` | Interactive ROI preview, scene previews, time series and QA plots | p200, p210 |
| `band_index_composite_utility.py` | Period planning, per-pixel composites, band export, COG writing | p210 |

---

## 5. Suggested learning path

To understand the method rather than every line, read these functions in this order:

1. `project_config.load_project` — how settings reach every notebook
2. `band_index_catalogue_utility.required_measurements` — which bands are loaded, and why only those
3. `band_index_stats_utility.compute_indices` — catalogue formulas first, spyndex fallback
4. `band_index_helper_utility.run_polygon_sensor` — one polygon, one sensor: load, mask, polygon statistics
5. `band_index_cleaning_utility.clean_scene_tables` — which scenes are kept
6. `band_index_stats_utility.aggregate_scene_stats` — scene means to period statistics
7. `band_index_composite_utility._composite_period` — one period: scene stack to per-pixel statistic (indices or bands)
8. `band_index_catalogue_utility.band_groups` — how the band export groups bands by resolution and platform

Everything else is plumbing around these.
