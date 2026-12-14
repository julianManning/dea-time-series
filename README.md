# 🛰️ dea-time-series

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25178002.svg)](https://doi.org/10.5281/zenodo.25178002)

<table align="right">
  <tr>
    <td align="center">
      <a href="Example/IMG/dea_time_series_badge.svg" target="_blank">
        <img src="Example/IMG/dea_time_series_badge.svg" width="120" alt="DEA Time Series logo">
      </a>
      <br>
      <b>👤 Julian Manning</b>
      <br>
      <sub>♻️ Last updated: <b>December 2026</b></sub>
      <br>
      <sub>📝 <b>DEA Band-Index Time-Series Workflow</b></sub>
      <br>
      <sub>📧 <a href="mailto:julian.manning@outlook.com">julian.manning@outlook.com</a></sub>
      <br>
      <sub>🔗 Connect on <a href="https://www.linkedin.com/in/julian-manning/">LinkedIn</a></sub>
    </td>
  </tr>
</table>

A memory-safe Python workflow for the **Digital Earth Australia (DEA) Sandbox** that turns **DEA Collection 3 Landsat and Sentinel-2 surface reflectance** into per-polygon spectral-index time series and per-pixel composites. It reads study sites from a shapefile or GeoPackage, previews them on an interactive multi-basemap map, computes 44 tested indices plus DEA Fractional Cover (and ~280 more through spyndex), cleans the scene record (missed cloud, outliers, optional tide filter, Landsat platform offsets), and exports daily, n-monthly and n-yearly CSVs, Cloud-Optimised GeoTIFF composites and, optionally, labelled reflectance bands. Every setting lives in one `project_config.yml`.

<br clear="right">

---

## 🌏 The Problem: Long Records, Small Sites, Tight Memory

DEA's Open Data Cube gives free access to more than 35 years of analysis-ready Landsat and Sentinel-2 imagery over Australia. Turning that archive into a clean, defensible time series for a set of small study sites (mangrove stands, wetlands, restoration plots) is harder than it looks:

1. **Memory limits**: the DEA Sandbox gives each user about 15 GB. Loading every band for a 38-year Landsat record over many polygons at once does not fit.
2. **Dirty scenes**: cloud masks miss thin cloud, haze and smoke; a single bad scene can dominate a monthly mean.
3. **Mixed platforms**: Landsat 5, 7, 8 and 9 (and Sentinel-2A/B/C) differ slightly in their bands, so a naive record shows steps where the platform changed, not where the site changed.
4. **Tides**: in intertidal sites, water at acquisition time changes the signal, so the tide height of each scene needs to be known.
5. **Reproducibility**: settings scattered across notebook cells drift apart between runs and between notebooks.

This workflow handles each of these in a transparent, notebook-driven pipeline.

---

## ⚡ Core Features

Instead of a "black-box" package, this repository is a transparent **Clone-and-Run Toolkit**: sequential Jupyter notebooks backed by small, documented modules in `Tools/`.

* **One Settings File**: every setting that changes the outputs (sites, sensors, time, indices, grid, masking, QA, clean-up, tide, composites, band export) is in `project_config.yml`, read by every notebook. The notebooks only choose what the figures show.
* **Shapefile or GeoPackage Input**: study polygons from a `.shp` or a `.gpkg` layer (a multi-layer GeoPackage names its layer), with invalid geometries repaired and stable site IDs added.
* **Interactive ROI Preview**: every polygon on a Folium map with five switchable basemaps (Esri World Imagery, Esri World Topo, OpenStreetMap, CartoDB Positron, CartoDB Dark Matter), coloured by site type, with tooltips (ID, name, type, area), labels, fullscreen and distance / area measuring tools, saved as standalone HTML.
* **Automatic Product Discovery**: every `ga_ls*_ard_3` and `ga_s2*m_ard_3` product is found by pattern, so Sentinel-2C and later platforms are never silently left out.
* **Band-Minimal, Time-Blocked Loading**: only the bands the selected indices need are read, a few years at a time, so long records and many polygons stay inside the Sandbox memory limit.
* **Tested Indices First, spyndex Second**: 44 hand-checked formulas (vegetation, moisture, water, salinity, built-up, minerals, mangrove, tasseled cap per sensor, red-edge) covering every index in DEA's `calculate_indices` are primary; any other name is computed with [spyndex](https://github.com/awesome-spectral-indices/spyndex) (~280 indices). Sensor support is derived from the bands each index needs.
* **Polygon-Level QA and Scene Clean-Up**: valid fraction is measured inside the polygon; a missed-cloud floor, a one-sided robust outlier test and a cross-site regional test remove bad scenes, and Landsat platform offsets are estimated from same-day pairs and pooled over sites. No reload is needed to change any of it.
* **Modelled Tide at Every Scene**: FES2022 tide height (m MSL, and m LAT at a reference gauge) at each acquisition time via `eo-tides`, with a per-site tidal-range coverage table and an optional tide filter.
* **Daily, Monthly and Yearly Outputs**: CSVs per polygon and index (scene statistics, statistics of scene means and exact pixel-pooled mean / std), and Cloud-Optimised GeoTIFFs: one per scene date (daily) or per-pixel composites (median, mean, percentiles, std, min, max) per n-month or n-year period.
* **Labelled Band Export**: optional multi-band reflectance composites, grouped by native resolution (Sentinel-2 10 / 20 / 60 m) or resampled to one grid, every band named in the file and in a JSON sidecar, so any index can be computed later.
* **Resumable**: scene statistics are cached with the settings that made them; re-runs skip finished polygons and existing rasters.

---

## 🗺️ Interactive ROI Preview

`p200` and `p210` show the study polygons on the interactive map; `p200` saves it as `OUTPUT/FIGs/Figure_01_ROI_Preview.html`.

> 📌 **Interactive maps on GitHub**: The notebooks' Folium maps are HTML/JavaScript outputs, which GitHub's notebook preview does not execute; it displays *"Make this Notebook Trusted to load map"* instead. This is a GitHub rendering limit, not an error: the maps are fully interactive when the notebooks run in Jupyter, and the saved `.html` file opens in any browser.

---

## 📂 Repository Structure

```text
dea-time-series/
│
├── p000_setup__environment.ipynb                # Step 0: kernel versions, settings, DEA band audit, index engine check
├── p200_analysis__band_index_time_series.ipynb  # Step 1: ROI preview → products → scene statistics → tide → clean-up → CSV
├── p210_analysis__band_index_composites.ipynb   # Step 2: per-pixel composites / daily GeoTIFFs (+ optional band export)
├── p900_utility__zip_output.ipynb               # Step 3: zip OUTPUT for download
├── p910_utility__delete_output.ipynb            # Step 4: delete OUTPUT (dry run by default)
├── project_config.yml                           # Every setting that changes the outputs
├── CODE_WALKTHROUGH.md                          # Run order and the Tools/ functions each notebook calls
├── CITATION.cff                                 # How to cite this software
│
├── Tools/                                       # Pipeline modules
│   ├── project_config.py                        # Reads project_config.yml, builds the run settings
│   ├── band_index_helper_utility.py             # Polygons (.shp / .gpkg), product discovery, loading, run loop, export
│   ├── band_index_catalogue_utility.py          # Index catalogue + spyndex fallback, band maps, band catalogue
│   ├── band_index_stats_utility.py              # Reflectance, indices, polygon statistics, temporal aggregation
│   ├── band_index_plot_utility.py               # Interactive ROI map, scene previews, time series, QA plots
│   ├── band_index_cleaning_utility.py           # Missed cloud, outliers, tide filter, platform offsets
│   ├── band_index_tide_utility.py               # FES2022 tide at each scene time (eo-tides), tide coverage
│   └── band_index_composite_utility.py          # Periods, per-pixel composites, daily rasters, band export, COG writing
│
├── Example/
│   ├── GPKG/Moreton_Bay_Mangrove_EPSG_7856.gpkg # Example study sites: 9 Moreton Bay mangrove polygons (Control / Test)
│   └── IMG/dea_time_series_badge.svg            # Repository logo
│
├── DATA/                                        # Your own study polygons (ignored by git)
│
└── OUTPUT/                                      # Created at run time (ignored by git)
    ├── Run_Config.json · Run_Log.csv · Output_Inventory_Clean.csv · Composite_Inventory.csv
    ├── FIGs/                                    # Figure_01_ROI_Preview.html, previews, time-series figures
    └── <Sensor>/
        ├── All_Polygons_<Sensor>_<Step>_Clean.csv
        └── <ID>_<Name>/
            ├── <ID>_<Name>_<Sensor>_Scene_Stats.csv / .json         # cache + settings
            ├── clean/<stem>_Scene_Stats_Clean.csv · clean/per_index/*.csv
            └── composites/<INDEX>/<stem>_<INDEX>_<Step>_<stat>_<period>.tif
                           Valid_Count/ · BANDS/<group>/*.tif + .json   # band export
```

`<Step>` is `Daily`, `Monthly_<n>` or `Yearly_<n>`.

---

## 🚀 Execution Workflow

### Step 0: Setup Check
Copy the repository to the DEA Sandbox. `project_config.yml` points to the example GeoPackage (`Example/GPKG/`, 9 Moreton Bay mangrove sites), so a fresh clone runs as is; for your own sites, set `polygons.path` (and `polygons.layer` for a multi-layer GeoPackage), then sensors, time ranges and indices. Run `p000_setup__environment.ipynb`:

* Lists the kernel's package versions, including `spyndex` and `folium`.
* Reads `project_config.yml` and checks the polygon file exists.
* Audits every band of the band catalogue against the measurements of each discovered DEA product.
* Checks the index engine against hand-written formulas.

### Step 1: Time Series
Run `p200_analysis__band_index_time_series.ipynb`:

* Check the ROI preview map and polygon table. Start with one polygon (`run.polygon_rows: [0]`).
* The run loads each sensor × polygon × time block, masks cloud and negative reflectance, computes the indices and the per-scene polygon statistics, and caches them.
* Modelled tide is added to each scene; the clean-up removes bad scenes and applies Landsat platform offsets.
* CSVs are written per polygon, index and step; QA previews and time-series figures go to `OUTPUT/FIGs/`.
* To change time steps or clean-up thresholds, edit `temporal` / `clean_up`, re-run the config cell, then the clean-up and export cells: no imagery is reloaded.

### Step 2: Composites and Band Export
Run `p210_analysis__band_index_composites.ipynb` after `p200`. With `composites.scene_source: clean` it uses exactly the scenes `p200` kept:

* `composites.steps`: `[daily, 1]` writes one GeoTIFF per kept scene date; `[monthly, n]` and `[yearly, n]` write per-pixel composites.
* `band_export.enabled: true` also writes labelled reflectance bands (see below).

### Steps 3–4: Download and Clean Up
`p900_utility__zip_output.ipynb` zips `OUTPUT/` for one download. `p910_utility__delete_output.ipynb` frees Sandbox space; it is a dry run unless `CONFIRM_DELETE = True`.

---

## 🧠 Method

| Step | What happens |
| :--- | :--- |
| **1. Products** | Every `ga_ls*_ard_3` and `ga_s2*m_ard_3` product in the datacube is discovered by pattern. |
| **2. Query** | One `load_ard` call per sensor × polygon × time block: polygon bounding box, `group_by="solar_day"`, one output CRS, only the required bands. |
| **3. Masking** | Fmask (or s2cloudless) with optional opening / dilation, contiguity mask, then any pixel with negative reflectance is removed. |
| **4. Indices** | Reflectance × 1e-4 → 0–1; tested catalogue formulas, spyndex for any other name. |
| **5. Polygon pixels** | Pixel centres inside the polygon (`grid.all_touched` optional), stacked to 1-D before any statistic. |
| **6. Scene statistics** | Mean, median, std (ddof 0), min, max, P10, P90, valid / total pixels, valid fraction, QA flag. |
| **7. Tide** | FES2022 tide height (m MSL; m LAT at the reference gauge) at each scene's acquisition time and polygon centroid. |
| **8. Clean-up** | Missed-cloud floor, one-sided robust outlier test, cross-site regional test, Landsat platform offsets pooled over polygons, optional tide filter. |
| **9. Aggregation** | Daily = kept scenes. Monthly / yearly = statistics of scene means and exact pixel-pooled mean / std, with explicit empty and single-scene periods. |

---

## 🌿 Indices

| Group | Indices | Sensors |
| :--- | :--- | :--- |
| Vegetation | NDVI, kNDVI, EVI, EVI2, SAVI, MSAVI, OSAVI, GNDVI, NIRv, LAI, SRVI | both |
| Moisture & Burn | NDMI, NBR, NBR2, NDTI, BAI | both |
| Water & Soil | NDWI, MNDWI, AWEI_ns, AWEI_sh, WI, SRWI, NDTI2 (turbidity), BSI, SI (salinity) | both |
| Built-Up | NDBI, BUI, BAEI, NBI | both |
| Snow & Minerals | NDSI, CMR, FMR, IOR | both |
| Mangrove | CMRI (NDVI − NDWI) | both |
| Tasseled Cap | TCB, TCG, TCW (Crist 1985) | Landsat only |
| Tasseled Cap (S2) | TCB_GSO, TCG_GSO, TCW_GSO (Nedkov 2017) | Sentinel-2 only |
| Red-Edge | NDRE, CIre, NDCI, MTCI | Sentinel-2 only |
| Fractional Cover | FC_PV, FC_NPV, FC_BS: read from DEA Fractional Cover (`ga_ls_fc_3`, percent), same cloud mask | Landsat only |

These tested formulas are primary; the header of `Tools/band_index_catalogue_utility.py` lists each one with its author and year. Two deliberately follow the original paper rather than DEA's `calculate_indices`: **AWEI_ns** (Feyisa 2014 sum; DEA's code multiplies) and **TCB** (SWIR2 +0.2303, Crist 1985; DEA's code −0.2303). List both tasselled cap sets in `indices` and each sensor uses its own. Any other name in `indices` is computed with spyndex using its published formula and default constants; indices needing bands DEA ARD lacks (thermal, kernels) are skipped. List them with `catalogue_table(include_spyndex=True)`.

---

## 🎛️ Band Export (p210, off by default)

| Sensor | File (group) | Bands (label) |
| :--- | :--- | :--- |
| Sentinel-2 | `10m` | S2_B02_blue, S2_B03_green, S2_B04_red, S2_B08_nir |
| Sentinel-2 | `20m` | S2_B05_re1, S2_B06_re2, S2_B07_re3, S2_B8A_nir2, S2_B11_swir1, S2_B12_swir2 |
| Sentinel-2 | `60m` | S2_B01_coastal |
| Landsat 5/7/8/9 | `30m` | LS_blue, LS_green, LS_red, LS_nir, LS_swir1, LS_swir2 |
| Landsat 8/9 (optional) | `30m_LS89` | LS89_coastal |
| Landsat 7 (optional) | `15m_LS7` | LS7_pan (ETM+, 520–900 nm) |
| Landsat 8/9 (optional) | `15m_LS89` | LS89_pan (OLI, 500–680 nm) |

Native resolution by default; `band_export.resolution: {sentinel2: 30}` puts every Sentinel-2 band on one 30 m grid (one file). Each band's label is its band description, with per-band tags (DEA name, spyndex code, native resolution, wavelength, platforms) and a JSON sidecar. Optional Landsat groups load only their own platforms' products, so they never mix with other platforms.

---

## ⚠️ Known Limits

* Landsat and Sentinel-2 values are not harmonised; compare trends and timing, not absolute values.
* `LAI` is the empirical Boegh et al. (2002) EVI relationship; treat it as relative outside cropland.
* Pixel-pooled percentiles are not produced for periods (only pooled mean / std are exact without reloading pixels).
* Daily composites write one file per index per kept scene: start with one polygon.

---

## 📋 Requirements
* A [DEA Sandbox](https://app.sandbox.dea.ga.gov.au/) account (Python 3.12 with `datacube`, `dea_tools`, `eo-tides`, `spyndex` and `folium` preinstalled), or any Open Data Cube environment indexed with DEA Collection 3 ARD.
* Study polygons as a shapefile or GeoPackage, in any CRS.
* Memory: the Sandbox limit of about 15 GB is respected by time-blocked loading; lower `performance.time_block_years` for very large polygons.

## 📚 Citation & Data Attribution
* **Citing this software**: use **"Cite this repository"** in the GitHub sidebar (generated from `CITATION.cff`), or cite the Zenodo archive: **[doi:10.5281/zenodo.25178002](https://doi.org/10.5281/zenodo.25178002)**.
* **DEA data**: Digital Earth Australia Collection 3 surface reflectance, © Geoscience Australia, licensed under CC BY 4.0.
* **spyndex**: Montero, D. et al. (2023). A standardized catalogue of spectral indices to advance the use of remote sensing in Earth system research. *Scientific Data* 10, 197.
* **Tides**: modelled with `eo-tides` (Geoscience Australia) and the FES2022 tide model.
* Index formula references are listed in `p200`'s References cell and in `band_index_catalogue_utility.py`.

## 🛡️ License
This project is open-source and available under the **[MIT License](https://opensource.org/licenses/MIT)**. You are free to use, modify, and distribute this software for personal, academic, or commercial projects.
