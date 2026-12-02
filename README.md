# Landsat LST Downscaling to 10m Resolution
## Overview

> **Version 3.0.0 (2 December 2026) corrects an error in the code archived with the paper (v2.0.0).**
> In v2.0.0, the dry-day filter joined each acquisition day with the precipitation of the **next** day
> instead of the **previous** day (`advance(-1, 'day')` instead of `advance(1, 'day')`). This changed the
> scene lists in every year, and therefore all results. Version 3.0.0 fixes this, drops Landsat scenes with
> no clear pixel in the study area, and stores the training sample and the 300 m residual as fixed assets,
> so that runs are exactly repeatable. The values reported in the published paper were produced with v2.0.0,
> so version 3.0.0 gives different values. Use version 3.0.0 for new work. The author apologizes for this error.

This repository contains a Google Earth Engine (GEE) framework for downscaling Landsat 8/9 Land Surface Temperature (LST) from 30 m to 10 m spatial resolution using machine learning and multi-source satellite data.

**Key Features:**
- Multi-algorithm support: Gradient Boosted Trees (GBT), Random Forest (RF), Support Vector Machine (SVM), and Classification and Regression Trees (CART)
- SAR ablation test to compare optical+SAR vs. optical-only model performance
- Automated dry-day filtering using local or ERA5-Land precipitation data
- Custom NDVI-based emissivity-corrected LST retrieval
- Configurable SWIR resampling strategy to minimize spectral index artifacts
- Residual correction for thermal consistency
- Built-in hyperparameter grid search (2D or 3D parameter sweeps)
- Batch processing for multi-year analysis

## Requirements

- **Google Earth Engine account** (sign up at https://earthengine.google.com/)
- Access to **GEE Code Editor** (https://code.earthengine.google.com/)
- No additional software installation required (runs entirely in GEE cloud)

## Input Data

All satellite data are freely accessible through Google Earth Engine:

| Dataset | GEE Collection ID | Spatial Resolution |
|---------|-------------------|-------------------|
| Landsat 8 Collection 2 Level 2 | `LANDSAT/LC08/C02/T1_L2` | 30 m (thermal) |
| Landsat 9 Collection 2 Level 2 | `LANDSAT/LC09/C02/T1_L2` | 30 m (thermal) |
| Sentinel-2 Level-2A | `COPERNICUS/S2_SR_HARMONIZED` | 10-20 m |
| Sentinel-1 GRD | `COPERNICUS/S1_GRD` | 10 m |
| ERA5-Land (optional) | `ECMWF/ERA5_LAND/HOURLY` | ~11 km |

Precipitation for the Warsaw case study (dry-day filter) is a public GEE table asset,
`projects/ee-abdurrahmanzaki20/assets/waw_precipitation`: daily totals (00-24 UTC) from the
Warszawa-Okęcie synoptic station. Source of data: Institute of Meteorology and Water Management -
National Research Institute (IMGW-PIB), https://danepubliczne.imgw.pl. The IMGW-PIB data were processed
(6-hour totals summed to daily totals).

## Quick Start

### 1. Copy Code to GEE

1. Open [GEE Code Editor](https://code.earthengine.google.com/)
2. Copy the contents of `lst_downscaling.js`
3. Paste into a new script

### 2. Configure Study Area

Replace the default Warsaw coordinates with your area:
```javascript
// SECTION 1: STUDY AREA
var aoi = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max]);

// Optional: Upload your boundary shapefile as GEE asset
var study_boundary = ee.FeatureCollection("projects/[your_project]/assets/[your_asset]");

// Toggle: true = clip outputs to study_boundary; false = clip to aoi rectangle
var CROP_TO_BOUNDARY = true;
```

### 3. Set Parameters
```javascript
// SECTION 3: PARAMETERS
var YEARS = [2021, 2022, 2023, 2024, 2025]; // Years to process
var ALGORITHM = 'RF';                        // 'GBT', 'RF', 'SVM', or 'CART'
var SUMMER_START_MONTH = 6;                  // Adjust for your region
var SUMMER_END_MONTH = 8;
var USE_LOCAL_PRECIP = false;                // false = use ERA5 (global)
var INDEX_STRATEGY = 'NATIVE_20M';          // SWIR resampling strategy (see below)
var ABLATION_OPTICAL_ONLY = false;           // true = exclude SAR predictors
```

### 4. Run Script

Click **Run** button. Processing time depends on area size.

## Methodology

### Workflow Diagram
```
Landsat 8/9 (30m LST)
         |
    Cloud Masking
         |
Dry-Day Filtering <------ Precipitation Data (local or ERA5)
         |
Emissivity Correction <--- NDVI (two-endmember model)
         |
Training Data (300m) <----- Sentinel-2 Indices (10m, strategy-dependent)
         |                  Sentinel-1 SAR (10m, optional via ablation toggle)
         |
   ML Model Training
    (GBT/RF/SVM/CART)
         |
  Prediction at 10m
         |
  Residual Correction
         |
  Downscaled LST (10m)
```

### Key Steps

1. **LST Retrieval:** Custom emissivity-corrected LST using NDVI-based two-endmember mixing model (e_vegetation = 0.982, e_soil = 0.971, e_water = 0.99). Standard Collection 2 LST is also computed for comparison.
2. **Dry-Day Filtering:** Keeps a scene only when daily precipitation was below the threshold on the acquisition day **and** on the previous day (default: 1 mm/day each, adjustable). Landsat scenes with no clear pixel inside the study area are also dropped (`MIN_CLEAR_PIXELS_AOI`).
3. **Predictor Variables:**
   - **Sentinel-2:** NDVI, NDBI, BSI, MNDWI, Albedo (5 predictors)
   - **Sentinel-1:** VV, VH, VV/VH ratio (3 predictors, optional via ablation toggle)
4. **Model Training:** Coarse resolution (300 m) using a 70/30 train-test split. The sample and its split column are stored once as a table asset, with a pixel key from the projected coordinates (see *Reproducing the published results*).
5. **Downscaling:** Prediction at fine resolution (10 m) followed by bilinear residual correction to preserve coarse-scale thermal consistency.

## SAR Ablation Test

The framework includes a built-in ablation test to evaluate whether Sentinel-1 SAR predictors improve downscaling accuracy:

```javascript
// Full model: 8 predictors (optical + SAR)
var ABLATION_OPTICAL_ONLY = false;

// Optical-only: 5 predictors (no SAR)
var ABLATION_OPTICAL_ONLY = true;
```

When `ABLATION_OPTICAL_ONLY = true`:
- Sentinel-1 processing is skipped entirely (saves computation)
- RF `variablesPerSplit` is automatically adjusted from 6 to 3 to maintain a comparable ratio of randomly selected features per split
- RF grid search ranges for `variablesPerSplit` are adjusted accordingly (from [2, 4, 6] to [2, 3, 4])
- Export filenames include `_OpticalOnly` or `_Full` tag for traceability

## Algorithm Selection

| Algorithm | Best For |
|-----------|----------|
| **GBT** | High accuracy, complex spatial patterns |
| **RF** | Balanced accuracy and speed |
| **SVM** | Small datasets, non-linear patterns |
| **CART** | Interpretability, fast processing |

*Performance varies by study area, season, and data quality.*

## SWIR Resampling Strategy (`INDEX_STRATEGY`)

Sentinel-2 SWIR bands (B11, B12) have a native resolution of 20 m. The strategy controls how they are handled when computing spectral indices at 10 m:

| Strategy | Description | Trade-off |
|----------|-------------|-----------|
| `NATIVE_20M` | Compute SWIR indices at 20 m, then bilinear-resample results to 10 m | Fewest edge artifacts; recommended default |
| `BILINEAR_BAND` | Bilinear-resample B11/B12 to 10 m before computing indices | Preserves 10 m detail but may produce edge artifacts |
| `NEAREST` | Default GEE nearest-neighbor resampling (fastest) | Fastest but may produce blocky artifacts |

```javascript
var INDEX_STRATEGY = 'NATIVE_20M'; // Recommended
```

The chosen strategy is included in the export filename for reproducibility (e.g., `Downscaled_LST_RF_NATIVE_20M_Full_Summer_2023.tif`).

## Reproducing the published results

Earth Engine does not guarantee a fixed row order for `image.sample()`, so a live sample and split can give
different test metrics from the same code. Version 3.0.0 therefore reads a stored sample and a stored
300 m residual:

```javascript
var SAMPLE_MODE   = 'FROZEN';  // 'EXPORT' = draw and save the sample; 'LIVE' = not saved (not reproducible)
var RESIDUAL_MODE = 'FROZEN';  // 'EXPORT' or 'EXPORT_FROM_SAMPLE' = save the 300 m residual; 'LIVE' = not saved
var COARSE_COV_MODE = 'LIVE';  // only needed if a residual export runs out of memory
var SAMPLE_ASSET_ROOT = 'projects/ee-abdurrahmanzaki20/assets/';
var PRINT_REPEATED_SPLITS = false; // true = 10 extra 70/30 splits per year (mean and SD of the metrics)
```

Assets used for the corrected Warsaw results (one per year, 2021-2025):

| Asset | Content |
|---|---|
| `lst_sample_NATIVE_20M_300m_<year>` | Training/test sample (main results) |
| `lst_sample_BILINEAR_BAND_300m_<year>`, `lst_sample_NEAREST_300m_<year>` | Samples for the index-strategy comparison |
| `lst_residual_RF_NATIVE_20M_300m_Full_<year>` | Stored 300 m residual for the 10 m maps |

If these assets cannot be read from your account, contact the author, or rebuild them with
`SAMPLE_MODE = 'EXPORT'` and `RESIDUAL_MODE = 'EXPORT_FROM_SAMPLE'` after setting `SAMPLE_ASSET_ROOT`
to your own project. **For a new study area**, set `SAMPLE_ASSET_ROOT` to your project, run once with
`SAMPLE_MODE = 'EXPORT'` (and run the export tasks), then switch to `'FROZEN'`; or use `'LIVE'` for quick tests.

Each stored sample keeps its own split columns (`random`, `random_sub`). The three index-strategy samples
contain the same pixels and the same LST values, but their splits are drawn separately, because Earth
Engine's `randomColumn()` values depend on the input table and not only on `pix_key`.

## Automatic self-test

`SELF_TEST = true` (the default) adds PASS or FAIL lines to the Console. The checks do not change any result.

| Check | What it tests | When it runs |
|---|---|---|
| [A] Dry-day rule | Five synthetic days (dry, wet, dry, dry, dry). Only days 4 and 5 may pass the previous-day rule. A next-day join (the error in v2.0.0) returns days 3 and 4 and prints FAIL. | Always, for any study area |
| [B] Scene lists | Number of Landsat 8, Landsat 9, Sentinel-2 and Sentinel-1 scenes per year and the Landsat acquisition dates, against the values of v3.0.0 | Warsaw settings only |
| [C] Model results | Train/test sizes and test RMSE per year (tolerance 0.0006 °C), for the full model, the optical-only model and the three index strategies | Published settings only (frozen samples, RF 500 trees); otherwise SKIPPED |

Expected Console output with the default settings (2021 shown; one line per year):

```
SELF-TEST [A] dry-day rule uses the previous day: PASS
SELF-TEST [B] scene lists 2021: PASS (L8 4, L9 0, S2 18, S1 29, Landsat dates 2021-06-10 2021-06-17 2021-06-19 2021-08-13)
SELF-TEST [C] RF_NATIVE_20M_Full 2021: PASS - test RMSE 2.1791 (expected 2.179), train/test 4240/1714 (expected 4240/1714)
```

[A] and [B] guard the scene selection. [C] guards the model stage. Because [C] reads the stored samples, it
does not detect a change in the scene selection; [A] and [B] do. With the v2.0.0 error put back into the
code on purpose, [A] and [B] print FAIL (for example, 2023 then contains the Landsat dates 2023-07-18
and 2023-08-20, and 17 instead of 12 Sentinel-1 scenes).

## Hyperparameter Tuning

### Enable Grid Search

```javascript
var GRID_SEARCH_ENABLED = true;
var GRID_SEARCH_YEAR = 2025;  // Test on one year to save compute
var ALGORITHM = 'RF';
var GRID_DIMENSIONS = 2;      // 2 = tune two parameter arrays; 3 = three (GBT and RF only)
```

Run script, inspect console results (RMSE table and R2 chart per combination), then update fixed hyperparameters:

```javascript
// After finding best parameters:
var RF_NUMBER_OF_TREES    = 500;
var RF_VARIABLES_PER_SPLIT = 6;
var GRID_SEARCH_ENABLED   = false; // Disable grid search for full processing
```

### Grid Arrays (per algorithm)

**GBT:**
```javascript
var GBT_GRID_NUM_TREES = [100, 300, 500];
var GBT_GRID_SHRINKAGE = [0.01, 0.02, 0.05];
var GBT_GRID_MAX_NODES = [10, 25, 50]; // Used only when GRID_DIMENSIONS = 3
```

**RF:**
```javascript
var RF_GRID_NUM_TREES          = [100, 300, 500];
var RF_GRID_VARIABLES_PER_SPLIT = [2, 4, 6];     // Auto-adjusted for ablation mode
var RF_GRID_MIN_LEAF_POP       = [1, 5, 10];     // Used only when GRID_DIMENSIONS = 3
```

**SVM:**
```javascript
var SVM_GRID_COST  = [1, 10, 100];
var SVM_GRID_GAMMA = [0.01, 0.1, 1.0];
```

**CART:**
```javascript
var CART_GRID_MAX_NODES    = [-1, 50, 100]; // -1 = unlimited
var CART_GRID_MIN_LEAF_POP = [1, 5, 10];
```

> Keep grid combinations to 27 or fewer to avoid GEE compute quota issues.

## Configuration Options

### Coordinate Reference System

```javascript
var USE_AUTO_UTM = false;    // true = auto-detect UTM from AOI centroid
var MANUAL_CRS  = 'EPSG:2178'; // Used only when USE_AUTO_UTM = false
```

### Precipitation Data

**Option 1: ERA5 (global, no upload needed)**
```javascript
var USE_LOCAL_PRECIP = false;
```

**Option 2: Local station data**
```javascript
var USE_LOCAL_PRECIP = true;
var LOCAL_PRECIP_ASSET = 'projects/[your_project]/assets/[precipitation_data]';
```

The Warsaw asset (`waw_precipitation`, IMGW-PIB station data, see *Input Data*) is public and is the default.

Required format for local data (FeatureCollection):
- `date` (string: `'YYYY-MM-dd'`)
- `daily_precip_mm` (number)

### Cloud Masking

```javascript
var CLOUD_COVER_MAX = 20;   // Max scene-level cloud cover % for initial filtering
var CLOUD_BUFFER_M  = 0;    // Buffer around cloud pixels in meters
                             // 0 = no buffer (used for Warsaw; recommended default)
                             // 100-300 = conservative masking for sensitivity analysis
                             //           Note: may increase data gaps in cloudy regions
```

Landsat cloud masking uses `QA_PIXEL` bits (fill, dilated cloud, cirrus, cloud, cloud shadow, snow, and confidence flags). Sentinel-2 masking uses the Scene Classification Layer (SCL classes 3, 8, 9, 10).

### Sentinel-1 Subsampling

For large areas with many S1 scenes, memory can be exceeded. Increase `S1_SUBSAMPLE_STEP` to reduce the number of scenes used:

```javascript
var S1_SUBSAMPLE_STEP = 2; // 1 = all scenes; 2 = every 2nd (50% reduction); 3 = 66% reduction
```

### Display Toggles

```javascript
var PRINT_SCENE_INFO       = false; // Print scene count, dates, and times per satellite
var SHOW_TRAIN_TEST_POINTS = false; // Add train/test sample points as map layers
var PRINT_IMPORTANCE       = false; // Variable importance (GBT, RF, CART only)
var PRINT_MODEL_STATS      = true;  // RMSE, MAE, R2 on train and test sets
```

### Export Toggles

```javascript
var EXPORT_STD_LST_TO_DRIVE    = false;  // Standard Collection 2 LST (30 m)
var EXPORT_CORR_LST_TO_DRIVE   = false;  // Emissivity-corrected LST (30 m)
var EXPORT_PREDICTORS_TO_DRIVE = false;  // All predictor bands per year (10 m)
var EXPORT_DOWNSCALED_TO_DRIVE = false;  // Downscaled LST (10 m) - main output
```

## Main Outputs

### 1. Downscaled LST (10 m)
- **Filename:** `Downscaled_LST_[ALGORITHM]_[INDEX_STRATEGY]_[Full/OpticalOnly]_Summer_[YEAR].tif`
- **Unit:** degrees Celsius
- **CRS:** Auto-detected UTM or manual EPSG

### 2. Emissivity-Corrected Landsat LST (30 m)
- **Filename:** `Corrected_LST_Summer_[YEAR].tif`
- Custom NDVI-based emissivity correction

### 3. Standard Landsat LST (30 m)
- **Filename:** `Standard_LST_Summer_[YEAR].tif`
- Collection 2 built-in thermal product

### 4. Console Outputs
- Model accuracy metrics (RMSE, MAE, R2) on train and test sets
- RMSE difference between test and train for overfitting check
- Variable importance for tree-based models
- Ablation mode status (full or optical-only)
- Scene counts and acquisition dates per satellite (optional)

## Study Area Portability

The framework is designed for easy adaptation to new regions:

1. **Change coordinates** in SECTION 1
2. **Update boundary asset** or set `CROP_TO_BOUNDARY = false` to use AOI rectangle only
3. **Update CRS** - auto-detects UTM, or set `MANUAL_CRS` to your local EPSG
4. **Adjust seasons** (`SUMMER_START_MONTH` / `SUMMER_END_MONTH`) - Northern Hemisphere: June-August; Southern Hemisphere: December-February
5. **Use ERA5** for precipitation (`USE_LOCAL_PRECIP = false`) - no local data needed
6. **Tune cloud threshold** (`CLOUD_COVER_MAX`) based on regional cloud frequency
7. **Run ablation test** to check whether SAR predictors improve accuracy for your study area

Tested successfully in:
- Warsaw, Poland (temperate, urban)
- *Add your study areas here after testing*

## Performance Notes

### Memory Management

For large study areas (> 500 km2):

```javascript
var S1_SUBSAMPLE_STEP = 2;   // Reduce Sentinel-1 scenes (50% reduction)
var NUM_PIXELS = 20000;      // Reduce training samples if needed (default: 40,000)
```

### Processing Time

Approximate processing time per year (excludes export):
- Small area (< 100 km2): 3-5 minutes
- Medium area (100-500 km2): 8-15 minutes
- Large area (> 500 km2): 20-40 minutes

## Troubleshooting

### Error: "Projection could not be parsed"
Ensure `PROJ_CRS` resolves to a plain JavaScript string (e.g., `'EPSG:32634'`). Check the console output line `Using coordinate system:` to verify.

### Error: "User memory limit exceeded"
```javascript
var S1_SUBSAMPLE_STEP = 3;  // Keep only 33% of Sentinel-1 scenes
var NUM_PIXELS = 20000;     // Reduce from default 40,000
```

### No LST data / all pixels masked
- Increase `CLOUD_COVER_MAX` (try 30)
- Relax dry-day filtering: increase `PRECIP_THRESHOLD` to 2-5 mm
- Enable `PRINT_SCENE_INFO = true` to inspect available scene counts and dates

### Export fails
- Ensure study area is under ~10,000 km2 per export task
- Confirm `PROJ_CRS` is printed correctly as a string in the console

## Citation

Zaki, A. (2026). Downscaling Landsat LST to 10 m in Google Earth Engine: assessing SAR contribution and reducing spatial artifacts using Sentinel-1 and Sentinel-2 in Warsaw. Advances in Space Research, 78(5), 4183-4200. https://doi.org/10.1016/j.asr.2026.07.004

Code archive (all versions): https://doi.org/10.5281/zenodo.20467458

## Changelog

### v3.0.0 (2 December 2026) - Correction after publication
- **Bug fix (dry-day filter):** precipitation records are now shifted with `advance(1, 'day')`, so each acquisition day is checked against the previous day, as described in the paper. v2.0.0 used `advance(-1, 'day')` (next day).
- **Empty-scene filter:** Landsat scenes with fewer than `MIN_CLEAR_PIXELS_AOI` clear pixels in the study area are dropped (one Landsat 9 scene in 2022, LC09_189023_20220612).
- **Frozen sample:** `SAMPLE_MODE` (`EXPORT` / `FROZEN` / `LIVE`); pixel key `pix_key` from projected coordinates; split columns `random` and `random_sub` keyed to `pix_key`.
- **Frozen residual:** `RESIDUAL_MODE` (`EXPORT` / `EXPORT_FROM_SAMPLE` / `FROZEN` / `LIVE`), exported on the fixed 300 m grid. Two identical exports of the 2022 10 m map are now bit-identical.
- **Optional:** `COARSE_COV_MODE` (stored 300 m predictor stack), `PRINT_REPEATED_SPLITS` / `N_SPLITS` (repeated 70/30 splits), `GRID_PRINT_EACH` (one print per grid-search combination).
- **Self-test:** `SELF_TEST = true` (default) prints PASS or FAIL lines in the Console: [A] the dry-day rule on a synthetic five-day record, [B] the Warsaw scene lists, [C] the Warsaw sample sizes and test RMSE (see *Automatic self-test*).
- **Bug fix (ERA5-Land option, not used for the Warsaw results):** with `USE_LOCAL_PRECIP = false`, the daily total is now the accumulated `total_precipitation` at 00 UTC of the next day. Earlier versions summed the 24 accumulated hourly values, which overstated daily precipitation several-fold (1.7 mm instead of 0.4 mm over Warsaw on 10 July 2024).
- **Comments:** a day whose previous day is missing from the precipitation record is dropped by the join and never counts as dry (the comment said it defaulted to 0). `randomColumn()` values depend on the input table, so each stored sample has its own split.
- All results reported in the paper (produced with v2.0.0) change with this version. Hyperparameters are unchanged (RF, 500 trees, 6 variables per split).


### v2.0.0 (March 2026) - Revised manuscript version
- Added SAR ablation test (`ABLATION_OPTICAL_ONLY` toggle) to compare optical+SAR vs. optical-only model performance
- Automatic adjustment of RF `variablesPerSplit` (6 for full model, 3 for optical-only) to maintain proper RF randomization during ablation
- Separate covariate lists (`COVARIATES_FULL`, `COVARIATES_OPTICAL`) with conditional selection based on ablation mode
- Sentinel-1 processing is skipped when `ABLATION_OPTICAL_ONLY = true` to save computation
- Export filenames now include ablation tag (`_Full` or `_OpticalOnly`)
- Fixed vegetation emissivity value from 0.987 to 0.982 (matching Rajan et al., 2022)
- Removed MODIS validation module (no longer part of the manuscript workflow)
- Ablation mode status printed at script startup

### v1.0.0 (February 2026) - Initial release
- Multi-algorithm LST downscaling framework (GBT, RF, SVM, CART)
- Grid search with 2D/3D parameter sweeps
- Three SWIR index computation strategies
- MODIS Terra/Aqua validation workflow
- ERA5-Land and local precipitation support

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### MIT License Summary
- Commercial use allowed
- Modification allowed
- Distribution allowed
- Private use allowed
- Must include original license and copyright notice
- No warranty provided

## Acknowledgments

**Satellite Data:**
- Landsat 8/9: USGS/NASA
- Sentinel-2 and Sentinel-1: ESA/Copernicus
- ERA5-Land: ECMWF

**Platform:** Google Earth Engine

**References:**
- Emissivity values from Rajan et al. (2022) and Deng & Wu (2013)
- Albedo coefficients from Bonafoni & Sekertekin (2020)

## Contact

**Author:** Abdurrahman Zaki  
**Email:** abdzak@amu.edu.pl / abdurrahman.zaki20@pwk.undip.ac.id  
**ORCID:** [0000-0001-9759-7293](https://orcid.org/0000-0001-9759-7293)  
**Institution:** Faculty of Geographical and Geological Sciences, Adam Mickiewicz University, Poznan


**Last Updated:** 18.03.2026  
**Version:** 2.0.0  
**DOI:** [10.5281/zenodo.18526671](https://doi.org/10.5281/zenodo.18526671)
