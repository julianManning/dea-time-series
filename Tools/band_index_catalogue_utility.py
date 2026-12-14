"""
Band Index Catalogue (Landsat & Sentinel-2, DEA Collection 3)

A single, transparent registry of spectral band indices and the DEA band names each
sensor needs to compute them. The registry drives three things in the pipeline:

- Which DEA measurements are loaded (only the bands the selected indices use, so the
  15 GB Sandbox memory limit is respected).
- Which indices are valid for each sensor (red-edge indices are Sentinel-2 only).
- The index formulas themselves, written on surface reflectance scaled to 0-1.

Key Features:
- One formula per index, shared by both sensors via generic band names
  (blue, green, red, nir, swir1, swir2, red_edge_1..3).
- Sentinel-2 NIR band choice is explicit: B8 (`nbart_nir_1`, broad, DEA default) or
  B8A (`nbart_nir_2`, narrow, closer to the Landsat OLI NIR band).
- Formulas follow the published definitions; where DEA's `calculate_indices` differs
  this is noted next to the formula.
- The catalogue below is primary (tested). Any other name is looked up in spyndex (Awesome
  Spectral Indices, ~280 indices) as a fallback; its formula and default constants are used.
- Band catalogue (`BAND_CATALOGUE`): every DEA ARD reflectance band with a stable label,
  native resolution, centre wavelength, platforms and spyndex code, for the band export.
- An index can be limited to some sensors (`"sensors"` in its entry): Landsat tasseled cap
  uses Crist (1985), Sentinel-2 uses Nedkov (2017); list both sets and each sensor runs its own.
- Fractional cover (FC_PV, FC_NPV, FC_BS) is not a formula: it is read from the DEA Fractional
  Cover product (`ga_ls_fc_3`, Landsat only) on the same grid and dates as the reflectance.

Index reference list (formula variant used here; all formulas on 0-1 surface reflectance)
    AWEI_ns  (Automated Water Extraction Index, no shadows, Feyisa et al. 2014) *
    AWEI_sh  (Automated Water Extraction Index, shadows, Feyisa et al. 2014)
    BAEI     (Built-Up Area Extraction Index, Bouzekri et al. 2015)
    BAI      (Burn Area Index, Martin 1998)
    BSI      (Bare Soil Index, Rikimaru et al. 2002)
    BUI      (Built-Up Index, He et al. 2010)
    CIre     (Red-Edge Chlorophyll Index B7/B5 - 1, Gitelson et al. 2003) - Sentinel-2 only
    CMR      (Clay Minerals Ratio, Drury 1987)
    CMRI     (Combined Mangrove Recognition Index, NDVI - NDWI, Gupta et al. 2018)
    EVI      (Enhanced Vegetation Index, Huete et al. 2002)
    EVI2     (Two-band Enhanced Vegetation Index, Jiang et al. 2008)
    FC_BS    (Bare Soil fraction, DEA Fractional Cover product, Geoscience Australia) - Landsat only
    FC_NPV   (Non-Photosynthetic Vegetation fraction, DEA Fractional Cover product, Geoscience Australia) - Landsat only
    FC_PV    (Photosynthetic Vegetation fraction, DEA Fractional Cover product, Geoscience Australia) - Landsat only
    FMR      (Ferrous Minerals Ratio, Segal 1982)
    GNDVI    (Green Normalised Difference Vegetation Index, Gitelson et al. 1996)
    IOR      (Iron Oxide Ratio, Segal 1982)
    kNDVI    (Kernel Normalised Difference Vegetation Index, Camps-Valls et al. 2021)
    LAI      (Leaf Area Index from EVI, Boegh et al. 2002)
    MNDWI    (Modified Normalised Difference Water Index, Xu 2006)
    MSAVI    (Modified Soil Adjusted Vegetation Index, Qi et al. 1994)
    MTCI     (MERIS Terrestrial Chlorophyll Index, Dash & Curran 2004) - Sentinel-2 only
    NBI      (New Built-Up Index, Jieli et al. 2010; form as in DEA calculate_indices)
    NBR      (Normalised Burn Ratio, Lopez Garcia & Caselles 1991)
    NBR2     (Normalised Burn Ratio 2, USGS; same form as NDTI)
    NDBI     (Normalised Difference Built-Up Index, Zha et al. 2003)
    NDCI     (Normalised Difference Chlorophyll Index, Mishra & Mishra 2012) - Sentinel-2 only
    NDMI     (Normalised Difference Moisture Index, Gao 1996)
    NDRE     (Normalised Difference Red-Edge Index, Barnes et al. 2000) - Sentinel-2 only
    NDSI     (Normalised Difference Snow Index, Hall et al. 1995)
    NDTI     (Normalised Difference Tillage Index, Van Deventer et al. 1997)
    NDTI2    (Normalised Difference Turbidity Index, Lacaux et al. 2007)
    NDVI     (Normalised Difference Vegetation Index, Rouse et al. 1973)
    NDWI     (Normalised Difference Water Index, McFeeters 1996)
    NIRv     (Near-Infrared Reflectance of Vegetation, Badgley et al. 2017)
    OSAVI    (Optimised Soil Adjusted Vegetation Index, Rondeaux et al. 1996)
    SAVI     (Soil Adjusted Vegetation Index, L = 0.5, Huete 1988)
    SI       (Salinity Index, sqrt(Blue x Red), Khan et al. 2001; not spyndex's Shadow Index)
    SRVI     (Symbolic Regression Vegetation Index, Chrysostomou 2026)
    SRWI     (Symbolic Regression Water Index, Chrysostomou 2026)
    TCB      (Tasseled Cap Brightness, Crist 1985) * - Landsat only
    TCG      (Tasseled Cap Greenness, Crist 1985) - Landsat only
    TCW      (Tasseled Cap Wetness, Crist 1985) - Landsat only
    TCB_GSO  (Tasseled Cap Brightness, Nedkov 2017) - Sentinel-2 only
    TCG_GSO  (Tasseled Cap Greenness, Nedkov 2017) - Sentinel-2 only
    TCW_GSO  (Tasseled Cap Wetness, Nedkov 2017) - Sentinel-2 only
    WI       (Water Index, Fisher et al. 2016)
  * Differs from DEA's calculate_indices, kept as in the original paper:
    AWEI_ns  = 4(G - SWIR1) - (0.25 NIR + 2.75 SWIR2); DEA's code multiplies (0.25 NIR x 2.75 SWIR2).
    TCB      SWIR2 coefficient +0.2303 (Crist 1985); DEA's code uses -0.2303.
  Any other name is taken from spyndex (its own formula and reference).

Author: Julian Manning
Created: October 2026
Email: julian.manning@outlook.com
LinkedIn: https://www.linkedin.com/in/julian-manning/
"""

# ---------------- Core / Standard Library ----------------
from typing import Optional

# ---------------- Data Handling ----------------
import numpy as np
import pandas as pd


# ====================================================================================================
# SENSOR BAND MAPS (generic name -> DEA Collection 3 measurement name)
# ====================================================================================================

SENSORS = ("landsat", "sentinel2")

SENSOR_LABELS = {
    "landsat": "Landsat",
    "sentinel2": "Sentinel-2",
}

_LANDSAT_BANDS = {
    "blue": "nbart_blue",
    "green": "nbart_green",
    "red": "nbart_red",
    "nir": "nbart_nir",
    "swir1": "nbart_swir_1",
    "swir2": "nbart_swir_2",
}

_SENTINEL2_BANDS = {
    "coastal": "nbart_coastal_aerosol",  # B1 (60 m)
    "blue": "nbart_blue",          # B2
    "green": "nbart_green",        # B3
    "red": "nbart_red",            # B4
    "red_edge_1": "nbart_red_edge_1",  # B5 (20 m)
    "red_edge_2": "nbart_red_edge_2",  # B6 (20 m)
    "red_edge_3": "nbart_red_edge_3",  # B7 (20 m)
    "nir": "nbart_nir_1",          # B8 (10 m, broad) - replaced by B8A when s2_nir="narrow"
    "nir_2": "nbart_nir_2",        # B8A (20 m, narrow) - spyndex "N2"
    "swir1": "nbart_swir_2",       # B11 (20 m) - DEA numbers S2 SWIR from 1 = B10 (cirrus)
    "swir2": "nbart_swir_3",       # B12 (20 m)
}

# Native pixel size (m) used as the default output resolution
NATIVE_RESOLUTION = {
    "landsat": 30,
    "sentinel2": 10,
}


def sensor_band_map(sensor: str, s2_nir: str = "broad") -> dict:
    """
    Return the generic -> DEA measurement name map for a sensor.

    Args:
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        s2_nir (str, optional): Sentinel-2 NIR choice. ``"broad"`` = B8 (`nbart_nir_1`, DEA
            default, 10 m); ``"narrow"`` = B8A (`nbart_nir_2`, 20 m, spectrally closer to
            Landsat OLI band 5). Ignored for Landsat. Defaults to ``"broad"``.

    Returns:
        dict: Generic band name -> DEA measurement name.
    """
    sensor = _check_sensor(sensor)
    if sensor == "landsat":
        return dict(_LANDSAT_BANDS)
    band_map = dict(_SENTINEL2_BANDS)
    if s2_nir == "narrow":
        band_map["nir"] = "nbart_nir_2"
    elif s2_nir != "broad":
        raise ValueError("s2_nir must be 'broad' (B8) or 'narrow' (B8A)")
    return band_map


def _check_sensor(sensor: str) -> str:
    sensor = str(sensor).lower().replace("-", "").replace("_", "")
    aliases = {"landsat": "landsat", "ls": "landsat", "sentinel2": "sentinel2", "s2": "sentinel2"}
    if sensor not in aliases:
        raise ValueError(f"Unknown sensor '{sensor}'. Use one of {SENSORS}.")
    return aliases[sensor]


# ====================================================================================================
# INDEX FORMULAS (inputs are surface reflectance scaled to 0-1)
# ====================================================================================================

def _nd(a, b):
    """Normalised difference (a - b) / (a + b)."""
    return (a - b) / (a + b)


def _ndvi(b):
    return _nd(b["nir"], b["red"])


def _evi(b):
    return 2.5 * (b["nir"] - b["red"]) / (b["nir"] + 6.0 * b["red"] - 7.5 * b["blue"] + 1.0)


INDEX_CATALOGUE = {
    # ---------------- Vegetation: greenness / structure ----------------
    "NDVI": {
        "name": "Normalised Difference Vegetation Index",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": _ndvi,
        "range": (-1.0, 1.0),
        "reference": "Rouse et al. (1973)",
    },
    "kNDVI": {
        "name": "Kernel NDVI (RBF kernel, sigma = 0.5(NIR + Red))",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": lambda b: np.tanh(_ndvi(b) ** 2),
        "range": (0.0, 1.0),
        "reference": "Camps-Valls et al. (2021)",
    },
    "EVI": {
        "name": "Enhanced Vegetation Index",
        "group": "Vegetation",
        "bands": ("nir", "red", "blue"),
        "func": _evi,
        "range": (-1.0, 1.0),
        "reference": "Huete et al. (2002)",
    },
    "EVI2": {
        "name": "Two-band Enhanced Vegetation Index",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": lambda b: 2.5 * (b["nir"] - b["red"]) / (b["nir"] + 2.4 * b["red"] + 1.0),
        "range": (-1.0, 1.0),
        "reference": "Jiang et al. (2008)",
    },
    "SAVI": {
        "name": "Soil Adjusted Vegetation Index (L = 0.5)",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": lambda b: 1.5 * (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 0.5),
        "range": (-1.5, 1.5),
        "reference": "Huete (1988)",
    },
    "MSAVI": {
        "name": "Modified Soil Adjusted Vegetation Index (MSAVI2)",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": lambda b: (
            2.0 * b["nir"] + 1.0
            - np.sqrt((2.0 * b["nir"] + 1.0) ** 2 - 8.0 * (b["nir"] - b["red"]))
        ) / 2.0,
        "range": (-1.0, 1.0),
        "reference": "Qi et al. (1994)",
    },
    "OSAVI": {
        "name": "Optimised Soil Adjusted Vegetation Index",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": lambda b: (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 0.16),
        "range": (-1.0, 1.0),
        "reference": "Rondeaux et al. (1996)",
    },
    "GNDVI": {
        "name": "Green Normalised Difference Vegetation Index",
        "group": "Vegetation",
        "bands": ("nir", "green"),
        "func": lambda b: _nd(b["nir"], b["green"]),
        "range": (-1.0, 1.0),
        "reference": "Gitelson et al. (1996)",
    },
    "NIRv": {
        "name": "Near-Infrared Reflectance of Vegetation",
        "group": "Vegetation",
        "bands": ("nir", "red"),
        "func": lambda b: _ndvi(b) * b["nir"],
        "range": (-0.2, 0.6),
        "reference": "Badgley et al. (2017)",
    },
    "LAI": {
        "name": "Leaf Area Index (empirical, from EVI)",
        "group": "Vegetation",
        "bands": ("nir", "red", "blue"),
        "func": lambda b: 3.618 * _evi(b) - 0.118,
        "range": (0.0, 6.0),
        "reference": "Boegh et al. (2002)",
    },
    # ---------------- Vegetation: moisture / disturbance ----------------
    "NDMI": {
        "name": "Normalised Difference Moisture Index",
        "group": "Moisture & Burn",
        "bands": ("nir", "swir1"),
        "func": lambda b: _nd(b["nir"], b["swir1"]),
        "range": (-1.0, 1.0),
        "reference": "Gao (1996)",
    },
    "NBR": {
        "name": "Normalised Burn Ratio",
        "group": "Moisture & Burn",
        "bands": ("nir", "swir2"),
        "func": lambda b: _nd(b["nir"], b["swir2"]),
        "range": (-1.0, 1.0),
        "reference": "Lopez Garcia & Caselles (1991)",
    },
    "NDTI": {
        "name": "Normalised Difference Tillage Index",
        "group": "Moisture & Burn",
        "bands": ("swir1", "swir2"),
        "func": lambda b: _nd(b["swir1"], b["swir2"]),
        "range": (-0.5, 0.5),
        "reference": "Van Deventer et al. (1997)",
    },
    "NBR2": {
        "name": "Normalised Burn Ratio 2",
        "group": "Moisture & Burn",
        "bands": ("swir1", "swir2"),
        "func": lambda b: _nd(b["swir1"], b["swir2"]),
        "range": (-0.5, 0.5),
        "reference": "USGS Landsat Spectral Indices product guide (NBR2; same form as NDTI)",
    },
    # ---------------- Water / soil ----------------
    "NDTI2": {
        "name": "Normalised Difference Turbidity Index",
        "group": "Water & Soil",
        "bands": ("red", "green"),
        "func": lambda b: _nd(b["red"], b["green"]),
        "range": (-1.0, 1.0),
        "reference": "Lacaux et al. (2007)",
    },
    "SRWI": {
        "name": "Symbolic Regression Water Index",
        "group": "Water & Soil",
        "bands": ("green", "blue", "nir", "swir1"),
        "func": lambda b: _nd(b["green"] + b["blue"], b["nir"] + b["swir1"]),
        "range": (-1.0, 1.0),
        "reference": "Chrysostomou (2026)",
    },
    "SI": {
        "name": "Salinity Index, sqrt(Blue x Red) (salt-crust proxy; not spyndex's Shadow Index)",
        "group": "Water & Soil",
        "bands": ("blue", "red"),
        "func": lambda b: np.sqrt(b["blue"] * b["red"]),
        "range": (0.0, 0.4),
        "reference": "Khan et al. (2001)",
    },
    "NDWI": {
        "name": "Normalised Difference Water Index",
        "group": "Water & Soil",
        "bands": ("green", "nir"),
        "func": lambda b: _nd(b["green"], b["nir"]),
        "range": (-1.0, 1.0),
        "reference": "McFeeters (1996)",
    },
    "MNDWI": {
        "name": "Modified Normalised Difference Water Index",
        "group": "Water & Soil",
        "bands": ("green", "swir1"),
        "func": lambda b: _nd(b["green"], b["swir1"]),
        "range": (-1.0, 1.0),
        "reference": "Xu (2006)",
    },
    "BSI": {
        "name": "Bare Soil Index",
        "group": "Water & Soil",
        "bands": ("swir1", "red", "nir", "blue"),
        "func": lambda b: _nd(b["swir1"] + b["red"], b["nir"] + b["blue"]),
        "range": (-1.0, 1.0),
        "reference": "Rikimaru et al. (2002)",
    },
    "AWEI_ns": {
        "name": "Automated Water Extraction Index (no shadows)",
        "group": "Water & Soil",
        "bands": ("green", "swir1", "nir", "swir2"),
        "func": lambda b: 4.0 * (b["green"] - b["swir1"]) - (0.25 * b["nir"] + 2.75 * b["swir2"]),
        "range": (-1.5, 0.5),
        "reference": "Feyisa et al. (2014)",
    },
    "AWEI_sh": {
        "name": "Automated Water Extraction Index (shadows)",
        "group": "Water & Soil",
        "bands": ("blue", "green", "nir", "swir1", "swir2"),
        "func": lambda b: (b["blue"] + 2.5 * b["green"] - 1.5 * (b["nir"] + b["swir1"])
                           - 0.25 * b["swir2"]),
        "range": (-1.0, 0.5),
        "reference": "Feyisa et al. (2014)",
    },
    "WI": {
        "name": "Water Index",
        "group": "Water & Soil",
        "bands": ("green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (1.7204 + 171.0 * b["green"] + 3.0 * b["red"] - 70.0 * b["nir"]
                           - 45.0 * b["swir1"] - 71.0 * b["swir2"]),
        "range": (-30.0, 10.0),
        "reference": "Fisher et al. (2016)",
    },
    # ---------------- Built-up ----------------
    "NDBI": {
        "name": "Normalised Difference Built-Up Index",
        "group": "Built-Up",
        "bands": ("swir1", "nir"),
        "func": lambda b: _nd(b["swir1"], b["nir"]),
        "range": (-1.0, 1.0),
        "reference": "Zha et al. (2003)",
    },
    "BUI": {
        "name": "Built-Up Index (NDBI - NDVI)",
        "group": "Built-Up",
        "bands": ("swir1", "nir", "red"),
        "func": lambda b: _nd(b["swir1"], b["nir"]) - _ndvi(b),
        "range": (-2.0, 2.0),
        "reference": "He et al. (2010)",
    },
    "BAEI": {
        "name": "Built-Up Area Extraction Index",
        "group": "Built-Up",
        "bands": ("red", "green", "swir1"),
        "func": lambda b: (b["red"] + 0.3) / (b["green"] + b["swir1"]),
        "range": (0.0, 3.0),
        "reference": "Bouzekri et al. (2015)",
    },
    "NBI": {
        "name": "New Built-Up Index (form as implemented in dea_tools)",
        "group": "Built-Up",
        "bands": ("swir1", "red", "nir"),
        "func": lambda b: (b["swir1"] + b["red"]) / b["nir"],
        "range": (0.0, 4.0),
        "reference": "Jieli et al. (2010)",
    },
    # ---------------- Burn, snow & minerals ----------------
    "BAI": {
        "name": "Burned Area Index",
        "group": "Moisture & Burn",
        "bands": ("red", "nir"),
        "func": lambda b: 1.0 / ((0.10 - b["red"]) ** 2 + (0.06 - b["nir"]) ** 2),
        "range": (0.0, 500.0),
        "reference": "Martin (1998)",
    },
    "NDSI": {
        "name": "Normalised Difference Snow Index (same form as MNDWI)",
        "group": "Snow & Minerals",
        "bands": ("green", "swir1"),
        "func": lambda b: _nd(b["green"], b["swir1"]),
        "range": (-1.0, 1.0),
        "reference": "Hall et al. (1995)",
    },
    "CMR": {
        "name": "Clay Minerals Ratio (SWIR1 / SWIR2)",
        "group": "Snow & Minerals",
        "bands": ("swir1", "swir2"),
        "func": lambda b: b["swir1"] / b["swir2"],
        "range": (0.5, 3.0),
        "reference": "Drury (1987)",
    },
    "FMR": {
        "name": "Ferrous Minerals Ratio (SWIR1 / NIR)",
        "group": "Snow & Minerals",
        "bands": ("swir1", "nir"),
        "func": lambda b: b["swir1"] / b["nir"],
        "range": (0.0, 3.0),
        "reference": "Segal (1982)",
    },
    "IOR": {
        "name": "Iron Oxide Ratio (Red / Blue)",
        "group": "Snow & Minerals",
        "bands": ("red", "blue"),
        "func": lambda b: b["red"] / b["blue"],
        "range": (0.0, 5.0),
        "reference": "Segal (1982)",
    },
    # ---------------- Mangrove ----------------
    "CMRI": {
        "name": "Combined Mangrove Recognition Index (NDVI - NDWI)",
        "group": "Mangrove",
        "bands": ("nir", "red", "green"),
        "func": lambda b: _ndvi(b) - _nd(b["green"], b["nir"]),
        "range": (-1.0, 2.0),
        "reference": "Gupta et al. (2018)",
    },
    # ---------------- Vegetation: extra (DEA calculate_indices) ----------------
    "SRVI": {
        "name": "Symbolic Regression Vegetation Index",
        "group": "Vegetation",
        "bands": ("nir", "red", "green", "swir1"),
        "func": lambda b: (2.0 * b["nir"] - 3.0 * b["red"]) / (b["nir"] + b["red"] + 0.5 * (b["green"] + b["swir1"])),
        "range": (-1.0, 2.0),
        "reference": "Chrysostomou (2026)",
    },
    # ---------------- Tasseled cap: Landsat (TM reflectance-factor coefficients) ----------------
    # Crist (1985), Landsat only (one set for LS5-9, as DEA's tasseled cap percentiles product).
    # Note: DEA's calculate_indices uses -0.2303 for SWIR2 in TCB; Crist (1985) gives +0.2303 (kept).
    "TCB": {
        "name": "Tasseled Cap Brightness",
        "group": "Tasseled Cap",
        "bands": ("blue", "green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (0.2043 * b["blue"] + 0.4158 * b["green"] + 0.5524 * b["red"]
                           + 0.5741 * b["nir"] + 0.3124 * b["swir1"] + 0.2303 * b["swir2"]),
        "range": (0.0, 1.0),
        "sensors": ("landsat",),
        "reference": "Crist (1985)",
    },
    "TCG": {
        "name": "Tasseled Cap Greenness",
        "group": "Tasseled Cap",
        "bands": ("blue", "green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (-0.1603 * b["blue"] - 0.2819 * b["green"] - 0.4934 * b["red"]
                           + 0.7940 * b["nir"] - 0.0002 * b["swir1"] - 0.1446 * b["swir2"]),
        "range": (-0.3, 0.5),
        "sensors": ("landsat",),
        "reference": "Crist (1985)",
    },
    "TCW": {
        "name": "Tasseled Cap Wetness",
        "group": "Tasseled Cap",
        "bands": ("blue", "green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (0.0315 * b["blue"] + 0.2021 * b["green"] + 0.3102 * b["red"]
                           + 0.1594 * b["nir"] - 0.6806 * b["swir1"] - 0.6109 * b["swir2"]),
        "range": (-0.5, 0.2),
        "sensors": ("landsat",),
        "reference": "Crist (1985)",
    },
    # ---------------- Tasseled cap: Sentinel-2 (Nedkov 2017, as in DEA calculate_indices) ----------------
    "TCB_GSO": {
        "name": "Tasseled Cap Brightness (Sentinel-2, Gram-Schmidt orthogonalisation)",
        "group": "Tasseled Cap",
        "bands": ("blue", "green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (0.0822 * b["blue"] + 0.136 * b["green"] + 0.2611 * b["red"]
                           + 0.5741 * b["nir"] + 0.3882 * b["swir1"] + 0.1366 * b["swir2"]),
        "range": (0.0, 1.0),
        "sensors": ("sentinel2",),
        "reference": "Nedkov (2017)",
    },
    "TCG_GSO": {
        "name": "Tasseled Cap Greenness (Sentinel-2, Gram-Schmidt orthogonalisation)",
        "group": "Tasseled Cap",
        "bands": ("blue", "green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (-0.0635 * b["blue"] + -0.168 * b["green"] + -0.348 * b["red"]
                           + 0.3895 * b["nir"] + -0.4587 * b["swir1"] + -0.4064 * b["swir2"]),
        "range": (-0.5, 0.3),
        "sensors": ("sentinel2",),
        "reference": "Nedkov (2017)",
    },
    "TCW_GSO": {
        "name": "Tasseled Cap Wetness (Sentinel-2, Gram-Schmidt orthogonalisation)",
        "group": "Tasseled Cap",
        "bands": ("blue", "green", "red", "nir", "swir1", "swir2"),
        "func": lambda b: (0.0649 * b["blue"] + 0.2802 * b["green"] + 0.3072 * b["red"]
                           + -0.0807 * b["nir"] + -0.4064 * b["swir1"] + -0.5602 * b["swir2"]),
        "range": (-0.5, 0.2),
        "sensors": ("sentinel2",),
        "reference": "Nedkov (2017)",
    },
    # ---------------- Fractional cover (DEA product, read not computed) ----------------
    "FC_PV": {
        "name": "Photosynthetic (green) vegetation (% of pixel, DEA Fractional Cover product)",
        "group": "Fractional Cover (DEA product, Landsat only)",
        "bands": ("fc_pv",),
        "func": lambda b: b["fc_pv"],
        "range": (0.0, 100.0),
        "sensors": ("landsat",),
        "reference": "DEA Fractional Cover (ga_ls_fc_3), Geoscience Australia",
    },
    "FC_NPV": {
        "name": "Non-photosynthetic vegetation (dead / dry) (% of pixel, DEA Fractional Cover product)",
        "group": "Fractional Cover (DEA product, Landsat only)",
        "bands": ("fc_npv",),
        "func": lambda b: b["fc_npv"],
        "range": (0.0, 100.0),
        "sensors": ("landsat",),
        "reference": "DEA Fractional Cover (ga_ls_fc_3), Geoscience Australia",
    },
    "FC_BS": {
        "name": "Bare soil (% of pixel, DEA Fractional Cover product)",
        "group": "Fractional Cover (DEA product, Landsat only)",
        "bands": ("fc_bs",),
        "func": lambda b: b["fc_bs"],
        "range": (0.0, 100.0),
        "sensors": ("landsat",),
        "reference": "DEA Fractional Cover (ga_ls_fc_3), Geoscience Australia",
    },
    # ---------------- Sentinel-2 only (red-edge) ----------------
    "NDRE": {
        "name": "Normalised Difference Red-Edge Index (NIR vs B5)",
        "group": "Red-Edge (S2 only)",
        "bands": ("nir", "red_edge_1"),
        "func": lambda b: _nd(b["nir"], b["red_edge_1"]),
        "range": (-1.0, 1.0),
        "reference": "Barnes et al. (2000)",
    },
    "CIre": {
        "name": "Red-Edge Chlorophyll Index (B7 / B5 - 1)",
        "group": "Red-Edge (S2 only)",
        "bands": ("red_edge_3", "red_edge_1"),
        "func": lambda b: b["red_edge_3"] / b["red_edge_1"] - 1.0,
        "range": (0.0, 5.0),
        "reference": "Gitelson et al. (2003); Clevers & Gitelson (2013)",
    },
    "NDCI": {
        "name": "Normalised Difference Chlorophyll Index",
        "group": "Red-Edge (S2 only)",
        "bands": ("red_edge_1", "red"),
        "func": lambda b: _nd(b["red_edge_1"], b["red"]),
        "range": (-1.0, 1.0),
        "reference": "Mishra & Mishra (2012)",
    },
    "MTCI": {
        "name": "MERIS Terrestrial Chlorophyll Index (S2 B6, B5, B4)",
        "group": "Red-Edge (S2 only)",
        "bands": ("red_edge_2", "red_edge_1", "red"),
        "func": lambda b: (b["red_edge_2"] - b["red_edge_1"]) / (b["red_edge_1"] - b["red"]),
        "range": (0.0, 6.0),
        "reference": "Dash & Curran (2004)",
    },
}

# Bands needed for true-colour QA plots
RGB_BANDS = ("red", "green", "blue")

# Fractional cover: variable name -> measurement of the DEA Fractional Cover product (percent, uint8)
FC_PRODUCT = "ga_ls_fc_3"
FC_BANDS = {"fc_pv": "pv", "fc_npv": "npv", "fc_bs": "bs"}


def fc_measurements(indices) -> list:
    """Fractional-cover measurements (pv / npv / bs) the indices need; empty when none is requested."""
    needed = [b for i in indices if i in INDEX_CATALOGUE for b in INDEX_CATALOGUE[i]["bands"] if b in FC_BANDS]
    return [FC_BANDS[b] for b in dict.fromkeys(needed)]


# ====================================================================================================
# SPYNDEX FALLBACK (indices not in INDEX_CATALOGUE)
# ====================================================================================================

# Generic band name -> spyndex (Awesome Spectral Indices) band code
SPYNDEX_CODES = {
    "coastal": "A", "blue": "B", "green": "G", "red": "R",
    "red_edge_1": "RE1", "red_edge_2": "RE2", "red_edge_3": "RE3",
    "nir": "N", "nir_2": "N2", "swir1": "S1", "swir2": "S2",
}
_CODE_TO_BAND = {code: band for band, code in SPYNDEX_CODES.items()}


def _spyndex():
    import spyndex  # imported only when a fallback index is used (preinstalled on the DEA Sandbox)
    return spyndex


def index_source(index: str) -> str:
    """``"custom"`` (INDEX_CATALOGUE, primary) or ``"spyndex"`` (fallback); KeyError if neither has it."""
    if index in INDEX_CATALOGUE:
        return "custom"
    if index in _spyndex().indices:
        return "spyndex"
    raise KeyError(f"Unknown index '{index}': not in INDEX_CATALOGUE or spyndex.indices.")


def spyndex_params(index: str) -> tuple:
    """
    Split a spyndex index's parameters into bands and constants.

    Returns:
        tuple: ``(bands, constants, unsupported)``: ``{code: generic band}``, ``{code: default value}``,
        and the codes with neither a DEA band nor a default constant (thermal, kernels, PAR ...).
    """
    sp = _spyndex()
    bands, constants, unsupported = {}, {}, []
    for code in sp.indices[index].bands:
        if code in _CODE_TO_BAND:
            bands[code] = _CODE_TO_BAND[code]
        elif code in sp.constants and sp.constants[code].default is not None:
            constants[code] = float(sp.constants[code].default)
        else:
            unsupported.append(code)
    return bands, constants, unsupported


def index_bands(index: str) -> tuple:
    """Generic band names an index needs (custom or spyndex)."""
    if index_source(index) == "custom":
        return tuple(INDEX_CATALOGUE[index]["bands"])
    bands, _, unsupported = spyndex_params(index)
    if unsupported:
        return tuple(bands.values()) + tuple(f"<{c}>" for c in unsupported)  # never on any sensor
    return tuple(bands.values())


def index_info(index: str) -> dict:
    """Name, group, plotting range (``None`` = unknown: plots use the 2-98th percentile) and reference."""
    if index_source(index) == "custom":
        spec = INDEX_CATALOGUE[index]
        return {"name": spec["name"], "group": spec["group"], "range": spec["range"],
                "reference": spec["reference"], "source": "custom"}
    sp = _spyndex().indices[index]
    return {"name": sp.long_name, "group": f"spyndex: {sp.application_domain}", "range": None,
            "reference": sp.reference, "source": "spyndex"}


# ====================================================================================================
# CATALOGUE QUERIES
# ====================================================================================================

def index_sensors(index: str) -> tuple:
    """Sensors that carry every band an index needs (and that the index is limited to, if its entry says so)."""
    bands = [b for b in index_bands(index) if b not in FC_BANDS]   # FC bands come from their own product
    allowed = INDEX_CATALOGUE.get(index, {}).get("sensors", SENSORS)
    return tuple(s for s in allowed if all(b in sensor_band_map(s) for b in bands))


def catalogue_table(include_spyndex: bool = False) -> pd.DataFrame:
    """
    Summarise the index catalogue as a table (one row per index).

    Args:
        include_spyndex (bool, optional): Also list every spyndex index not in the catalogue
            (fallback names usable in ``INDICES``). Defaults to False.

    Returns:
        pd.DataFrame: Index, source, name, group, generic bands, sensors and reference.
    """
    keys = list(INDEX_CATALOGUE)
    if include_spyndex:
        keys += [k for k in _spyndex().indices if k not in INDEX_CATALOGUE]
    rows = []
    for key in keys:
        info, sensors = index_info(key), index_sensors(key)
        rows.append({
            "Index": key,
            "Source": info["source"],
            "Name": info["name"],
            "Group": info["group"],
            "Bands": ", ".join(index_bands(key)),
            "Landsat": "✓" if "landsat" in sensors else "—",
            "Sentinel-2": "✓" if "sentinel2" in sensors else "—",
            "Reference": info["reference"],
        })
    return pd.DataFrame(rows)


def resolve_indices(indices, sensor: str, verbose: bool = True) -> list:
    """
    Validate a list of index names for one sensor and drop those the sensor cannot compute.

    Args:
        indices (list[str]): Requested index names: keys of ``INDEX_CATALOGUE`` (primary) or of
            ``spyndex.indices`` (fallback). Case-sensitive.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        verbose (bool, optional): Print what was dropped. Defaults to True.

    Returns:
        list[str]: Indices that can be computed for this sensor, in the requested order.
    """
    sensor = _check_sensor(sensor)
    unknown = []
    for i in indices:
        try:
            index_source(i)
        except KeyError:
            unknown.append(i)
    if unknown:
        raise KeyError(f"Unknown index name(s): {unknown}. Use a key of INDEX_CATALOGUE "
                       f"({list(INDEX_CATALOGUE)}) or of spyndex.indices (catalogue_table(include_spyndex=True)).")
    keep = [i for i in dict.fromkeys(indices) if sensor in index_sensors(i)]
    dropped = [i for i in indices if i not in keep]
    if verbose and dropped:
        print(f"\x1b[93m⚠️ {SENSOR_LABELS[sensor]}: skipping {dropped} (bands not available on this sensor)\x1b[0m")
    return keep


def required_measurements(indices, sensor: str, s2_nir: str = "broad", include_rgb: bool = False) -> list:
    """
    DEA measurement names needed to compute a set of indices (and optionally an RGB preview).

    Args:
        indices (list[str]): Index names already validated with :func:`resolve_indices`.
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        s2_nir (str, optional): Sentinel-2 NIR choice (``"broad"`` / ``"narrow"``).
        include_rgb (bool, optional): Also load red/green/blue for QA plots. Defaults to False.

    Returns:
        list[str]: Unique DEA measurement names, in a stable order.
    """
    band_map = sensor_band_map(sensor, s2_nir=s2_nir)
    generic = []
    for idx in indices:
        generic.extend(index_bands(idx))
    if include_rgb:
        generic.extend(RGB_BANDS)
    generic = [g for g in dict.fromkeys(generic) if g not in FC_BANDS]   # FC is loaded from its own product
    if not generic:
        generic = ["red"]   # FC-only runs still need one ARD band for the cloud mask
    order = list(band_map)
    generic.sort(key=order.index)
    # with s2_nir="narrow", "nir" and "nir_2" are both B8A: load it once
    return list(dict.fromkeys(band_map[g] for g in generic))


# ====================================================================================================
# BAND CATALOGUE (band export: every DEA ARD reflectance band, labelled)
# ====================================================================================================
# Checked against dc.list_measurements() on the DEA Sandbox, December 2026.
# Labels are stable across platforms: one label = one band definition. Landsat bands shared by
# LS5/7/8/9 carry one "LS_" label; bands only some platforms have get their own label and group,
# so they are never composited with scenes from platforms that lack them. LS7 (ETM+, 520-900 nm)
# and LS8/9 (OLI, 500-680 nm) panchromatic bands differ spectrally, so they are separate.
# Centre wavelengths (nm) are nominal; Landsat lists TM/ETM+ then OLI.

def _band(label, band, dea, code, res, wavelength, platforms, group, optional=False):
    return {"label": label, "band": band, "dea": dea, "spyndex": code, "native_res": res,
            "wavelength_nm": wavelength, "platforms": platforms, "group": group, "optional": optional}


BAND_CATALOGUE = {
    "landsat": [
        _band("LS_blue", "blue", "nbart_blue", "B", 30, "485 / 482", "LS5/7/8/9", "30m"),
        _band("LS_green", "green", "nbart_green", "G", 30, "560 / 561", "LS5/7/8/9", "30m"),
        _band("LS_red", "red", "nbart_red", "R", 30, "660 / 655", "LS5/7/8/9", "30m"),
        _band("LS_nir", "nir", "nbart_nir", "N", 30, "835 / 865", "LS5/7/8/9", "30m"),
        _band("LS_swir1", "swir1", "nbart_swir_1", "S1", 30, "1650 / 1609", "LS5/7/8/9", "30m"),
        _band("LS_swir2", "swir2", "nbart_swir_2", "S2", 30, "2215 / 2201", "LS5/7/8/9", "30m"),
        _band("LS89_coastal", "coastal", "nbart_coastal_aerosol", "A", 30, "443", "LS8/9", "30m_LS89", True),
        _band("LS7_pan", "pan", "nbart_panchromatic", None, 15, "710 (520-900)", "LS7", "15m_LS7", True),
        _band("LS89_pan", "pan", "nbart_panchromatic", None, 15, "590 (500-680)", "LS8/9", "15m_LS89", True),
    ],
    "sentinel2": [
        _band("S2_B01_coastal", "coastal", "nbart_coastal_aerosol", "A", 60, "443", "S2A/B/C", "60m"),
        _band("S2_B02_blue", "blue", "nbart_blue", "B", 10, "490", "S2A/B/C", "10m"),
        _band("S2_B03_green", "green", "nbart_green", "G", 10, "560", "S2A/B/C", "10m"),
        _band("S2_B04_red", "red", "nbart_red", "R", 10, "665", "S2A/B/C", "10m"),
        _band("S2_B05_re1", "red_edge_1", "nbart_red_edge_1", "RE1", 20, "705", "S2A/B/C", "20m"),
        _band("S2_B06_re2", "red_edge_2", "nbart_red_edge_2", "RE2", 20, "740", "S2A/B/C", "20m"),
        _band("S2_B07_re3", "red_edge_3", "nbart_red_edge_3", "RE3", 20, "783", "S2A/B/C", "20m"),
        _band("S2_B08_nir", "nir", "nbart_nir_1", "N", 10, "842", "S2A/B/C", "10m"),
        _band("S2_B8A_nir2", "nir_2", "nbart_nir_2", "N2", 20, "865", "S2A/B/C", "20m"),
        _band("S2_B11_swir1", "swir1", "nbart_swir_2", "S1", 20, "1610", "S2A/B/C", "20m"),
        _band("S2_B12_swir2", "swir2", "nbart_swir_3", "S2", 20, "2190", "S2A/B/C", "20m"),
    ],
}

# Product-name markers of the platforms each optional group needs
_GROUP_PRODUCT_MARKERS = {"30m_LS89": ("_ls8", "_ls9"), "15m_LS89": ("_ls8", "_ls9"), "15m_LS7": ("_ls7",)}


def band_table(sensor: Optional[str] = None) -> pd.DataFrame:
    """The band catalogue as a table (one row per band), for one sensor or both."""
    sensors = SENSORS if sensor is None else (_check_sensor(sensor),)
    return pd.DataFrame([{"Sensor": SENSOR_LABELS[s], **b} for s in sensors for b in BAND_CATALOGUE[s]])


def band_groups(sensor: str, resolution: Optional[float] = None, extras=()) -> list:
    """
    Output files of the band export for one sensor: which bands go together, at what pixel size.

    Args:
        sensor (str): ``"landsat"`` or ``"sentinel2"``.
        resolution (float, optional): ``None`` = native: one group per native resolution
            (S2 10 / 20 / 60 m). A value (e.g. 30) puts every band on that grid: one group, except
            that optional platform-specific Landsat groups always stay separate files.
        extras (iterable[str], optional): Optional groups to include: ``"30m_LS89"`` (coastal),
            ``"15m_LS7"`` and ``"15m_LS89"`` (panchromatic). Ignored for Sentinel-2.

    Returns:
        list[dict]: ``{"group", "resolution", "bands" (list of band dicts), "product_markers"}``.
    """
    sensor = _check_sensor(sensor)
    valid = {b["group"] for b in BAND_CATALOGUE[sensor] if b["optional"]}
    bad = [e for e in extras if e not in valid]
    if bad and sensor == "landsat":
        raise ValueError(f"Unknown Landsat band extras {bad}. Use any of {sorted(valid)}.")
    chosen = [b for b in BAND_CATALOGUE[sensor] if not b["optional"] or b["group"] in extras]
    groups = {}
    for b in chosen:
        if resolution is None:
            name, res = b["group"], b["native_res"]
        else:
            res = float(resolution)
            suffix = b["group"].split("_", 1)[1] if b["optional"] else ""
            name = f"{res:g}m" + (f"_{suffix}" if suffix else "")
        g = groups.setdefault(name, {"group": name, "resolution": res, "bands": [],
                                     "product_markers": _GROUP_PRODUCT_MARKERS.get(b["group"])})
        g["bands"].append(b)
    return list(groups.values())
