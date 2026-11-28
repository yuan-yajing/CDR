# Spatially correlated reversal risk in portfolios of temporary carbon dioxide removal

This repository holds the analysis code for the paper on spatially correlated reversal risk in portfolios of temporary carbon dioxide removal (CDR). The scripts build gridded annual records of wildfire and other natural forest disturbance from satellite, inventory and registry data; estimate reversal hazards (shrunk frequencies, discrete-time Cox models fitted with INLA, LANDFIRE historical floors) and their climate response (ISIMIP3b fire, CMIP6 drought); estimate the spatial dependence of reversal events on the latent scale (two-scale correlation functions, t copulas, INLA SPDE fields); derive the distribution of portfolio cooling and carbon losses; optimise afforestation portfolios and reserve (buffer) requirements under that dependence; compare the result with current registry buffer rules (ACR, Verra, CARB); validate it retrospectively in California, Australia, the Mediterranean and on registry projects; and produce the numbers and figures reported in the paper.

## Repository layout

```
.
├── analysis/                  analysis code; run every script from this folder
│   ├── NN_*.py, NNNa_*.py     numbered pipeline scripts (Python)
│   ├── *.R                    INLA fits (91, 104, 105) and reads of the Wu et al. data package (19, 36, 57a)
│   ├── fig_*.py               paper figures, figure numbers and shared figure styles
│   ├── psi_feedback.py        carbon-climate feedback version of the cooling kernel; patches script 66 at run time
│   ├── gfc_fire_other_worker.py, xlsx_dump.py   helper modules imported by 113 and 120a
│   ├── run_*.sh, run_cox_rerun.ps1              drivers for multi-step runs
│   └── fetch_landfire*.py, fetch_luh2_aim.sh, fetch_hasler_albedo.sh   download helpers
├── fetch_*.sh, fetch_*.py, refetch_*.sh, geturl.js   download scripts for the raw datasets
├── gfed5_urls.txt, nafi/list*.txt                    download lists read by fetch_gfed5.sh and fetch_nafi*.sh
├── requirements.txt, R_packages.txt
└── LICENSE
```

The scripts load each other by file path (`importlib.util.spec_from_file_location`); script 66 executes parts of 24, 28 and 31, and `psi_feedback.py` patches the loss kernel of 66 in 69, 83 and 88. All relative paths assume that `analysis/` is the working directory. Summary files, many comments and some dictionary keys are in Chinese. Several scripts (for example fig_results_a-d, 102, 103, 114) read numbers from earlier `out/summary_*.txt` files by their Chinese markers, so the summaries must be left as written.

## Expected data layout

The data are not part of the repository. The code expects the repository root to hold `analysis/` next to the data folders below (paths as seen from `analysis/`):

```
../raw/GFC_v110/          Hansen GFC v1.10 lossyear tiles, tree-cover exports and 1/12-degree aggregates
../raw/ERA5_SM/           ERA5 monthly soil water, GRIB
../raw/CEMS_FWI/          CEMS fire weather index, GRIB
../raw/ISIMIP3b_fire/     ISIMIP3b burnt area, NetCDF
../raw/LANDFIRE/pacific/  LANDFIRE LF2016 FRI raster for CA/OR/WA;  ../raw/LANDFIRE/attr/LF2016_FRI.csv
../gfw_drivers/           drivers_forest_loss_1km_2001_2025_v1_3.tif
../extracted/             EFDA country rasters (<country>/), calfire/, australia_gdb/
../anderegg/, ../anderegg2022/, ../data_availabilityMC_publish/, ../base_repo/
../luh2/, ../gfed5/, ../spei/, ../effis/, ../nafi/, ../albedo_hasler/, ../costs_austin/
../protocols/             registry protocol documents; ../protocols/inputs/ holds WHP, NIDRM, NFHL, census,
                          Badgley database and other protocol inputs
../mtbs_raw/, ../ads_raw/, ../census_raw/   MTBS, USDA IDS and Census inputs of 133a/133b (passed as arguments)
```

Results are written to `analysis/out/` (summaries), `analysis/out/wu/` (intermediate arrays and tables), `analysis/out/fig/` and `analysis/log/`. Create them before the first run: `mkdir -p out/wu out/fig log`.

## Raw datasets

| Dataset | Location | Scripts | Source |
|---|---|---|---|
| Hansen et al. Global Forest Change v1.10 (lossyear, treecover2000) | `../raw/GFC_v110`; Earth Engine `UMD/hansen/global_forest_change_2022_v1_10` | 54, 58, 62, 89, 113 | https://storage.googleapis.com/earthenginepartners-hansen/GFC-2022-v1.10 (downloaded by `58_wu_gfc_local.py fetch`) |
| Sims et al. 2025, drivers of forest loss v1.3 (1 km) | `../gfw_drivers` | 58, 62 | Zenodo record 19485190 |
| Earth Engine layers: RESOLVE Ecoregions 2017, ESA CCI AGB, ERA5-Land monthly aggregates, GLC-FCS30D, global forest management (GFM) | read in Earth Engine | 54, 58 | assets listed at the top of `54_wu_gee_export.py` |
| LANDFIRE LF2016 Remap FRI (and PFS) | `../raw/LANDFIRE` | 106 | LANDFIRE Product Service (`fetch_landfire.py`), attribute table from the national zip (`fetch_landfire_attr.py`) |
| ISIMIP3b burnt area (burntarea-total, monthly) | `../raw/ISIMIP3b_fire` | 84, 86 | https://data.isimip.org (`fetch_isimip_fire.py`) |
| CMIP6 Amon tas, pr (Pangeo) | read from `gs://cmip6`; catalog `out/wu/pangeo-cmip6.csv` | 53, 78 | Pangeo CMIP6 cloud data; catalog https://storage.googleapis.com/cmip6/pangeo-cmip6.csv |
| CEMS fire danger indices, historical (FWI) | `../raw/CEMS_FWI` | 73 | Copernicus EWDS dataset `cems-fire-historical-v1` (`fetch_fwi.py`) |
| GFED5 burned area | `../gfed5` | 74 | Zenodo record 7668424 (`fetch_gfed5.sh`) |
| LUH2 v2f transitions (IMAGE SSP1-2.6, MESSAGE SSP2-4.5, MAGPIE SSP5-8.5, AIM SSP3-7.0) and static data | `../luh2` | 68, 74, 76, 86, 117a | https://luh.umd.edu/LUH2/LUH2_v2f (`fetch_luh2.sh`, `fetch_luh2_aim.sh`; `staticData_quarterdeg.nc` from the same site) |
| ERA5 monthly soil water, layers 1-3 | `../raw/ERA5_SM` | 82, 91_inla_prepare | Copernicus CDS `reanalysis-era5-single-levels-monthly-means` (`fetch_era5_sm.py`) |
| SPEIbase v2.11, SPEI-12 | `../spei/spei12.nc` | 35, 78, 80, 82, 133c | https://spei.csic.es/database.html |
| CAL FIRE FRAP fire perimeters | `../extracted/calfire` | 34 | https://gis.data.cnra.ca.gov/datasets/CALFIRE-Forestry::california-fire-perimeters-all |
| Geoscience Australia, Bushfire Boundaries - Historical (2024 V3) | `../extracted/australia_gdb` | 49 | Geoscience Australia via data.gov.au |
| NAFI fire history, 250 m (Northern Territory) | `../nafi` | 63 | https://firenorth.org.au/nafi3/ (`fetch_nafi.sh`, `fetch_nafi_late.sh`) |
| EFFIS burnt areas (`modis.ba.poly`, 2016-2025; the 2000-2015 perimeters are provided by the JRC on request); Eurostat GISCO countries `CNTR_RG_10M_2020` | `../effis` | 77, 155, fig_global_maps | https://effis.jrc.ec.europa.eu; https://ec.europa.eu/eurostat/web/gisco |
| European Forest Disturbance Atlas (EFDA) | `../extracted/<country>` | 07, 17, 61 | Zenodo record 13333034 (`fetch_efda.sh`, `refetch_*.sh`) |
| MTBS burned-area boundaries and annual burn-severity mosaics | `../mtbs_raw` | 133a | https://www.mtbs.gov (perimeters); USFS EDW MTBS CONUS image service (tiles fetched by `133a --fetch`) |
| USDA Forest Service Insect and Disease Survey (IDS), Regions 5 and 6 | `../ads_raw` | 133b | https://www.fs.usda.gov/foresthealth/docs/IDS_Data_for_Download/ |
| US Census cartographic boundaries 2023 (states, counties, 1:500k) | `../census_raw`, `../protocols/inputs/census` | 88, 114, 121, 122, 133a, 133b, fig_results_b | https://www2.census.gov/geo/tiger/GENZ2023/shp/ |
| USFS Wildfire Hazard Potential 2023 (WHP) | `../protocols/inputs/whp2023` | 65, 72, 93 | USFS RMRS; image service in `65_protocol_inputs.py` |
| National Insect and Disease Risk Map 2012 (NIDRM) and 2024 composite hazard | `../protocols/inputs/nidrm2012` | 72, 99 | USDA Forest Service FHAAST |
| FEMA National Flood Hazard Layer (NFHL), county packages | `../protocols/inputs/nfhl_county` | 75, 121 | FEMA Map Service Center, https://msc.fema.gov |
| Badgley et al. forest-offsets database v1.0 | `../protocols/inputs/badgley_db` | 99, 102, 138a | Zenodo record 4630684 |
| CARB ARB Offset Credit Issuance Table (xlsx) | any path, passed to 138a | 138a | https://ww2.arb.ca.gov/our-work/programs/compliance-offset-program/arb-offset-credit-issuance |
| ACR Risk Tool v2.0; Verra AFOLU Non-Permanence Risk Tool v5.0 | `../protocols` | 64 | ACR and Verra websites (the rules are coded in `64_registry_protocols.py`) |
| Wu et al. 2026 data package | `../data_availabilityMC_publish/data_availabilityMC_publish` | 19, 36, 57a | figshare articles 27988139 and 27988190 (`fetch_figshare.sh`, `fetch_inputdata.sh`) |
| Anderegg et al. forest-risks archive v1.0 | `../anderegg` | 17 | Zenodo record 4741333 (`fetch_anderegg.sh`) |
| Anderegg et al. 2022 (Science 377:1099) data | `../anderegg2022` | 85 | figshare data of the article |
| Hasler et al. 2024 albedo radiative forcing | `../albedo_hasler` | 119a | Harvard Dataverse doi:10.7910/DVN/G17RXL (`fetch_hasler_albedo.sh`) |
| Austin et al. 2020 (Nat. Commun. 11:5946), Supplementary Data 4 | `../costs_austin/MOESM4.xlsx` | 120a | article supplementary information |
| Base-paper code (`cipo` package) | `../base_repo` | 98, psi_feedback | https://github.com/rostamimasoud/CDR_v1 |
| Canarini et al. 2017 (Soil Biol. Biochem. 112:90-99), Fig. 4 raster | `out/canarini/p6_img93.jpeg` | 52 | image embedded on page 6 of the article PDF |
| Nino 3.4 and DMI indices; World Bank WGI | downloaded at run time | 110; 65 | NOAA PSL; World Bank API |

Notes on the inputs:

- `fetch_anderegg.sh`, `fetch_efda.sh`, `refetch_*.sh` and `fetch_gfed5.sh` read the Zenodo record metadata from `anderegg_meta.json`, `efda_meta.json` and `gfed5_meta.json` in the repository root. Save them first, e.g. `curl -L https://zenodo.org/api/records/13333034 -o efda_meta.json` (records 4741333, 13333034 and 7668424). The EFDA zip files are unpacked to `../extracted/<country>/`.
- `fetch_era5_sm.py` and `fetch_fwi.py` read the CDS/EWDS key from `~/.cdsapirc`. Scripts 54 and 58 need an authenticated Earth Engine client and the environment variable `EE_PROJECT` (Google Cloud project id). 54 exports to and downloads from Google Drive.
- `../base_repo/cipo_min/` must contain an empty `__init__.py` and copies of `cipo/climate.py`, `cipo/expsum.py` and `cipo/profiles.py` from the base-paper repository; 98 and `psi_feedback.py` import only these modules.
- Download scripts honour the standard `HTTPS_PROXY` / `HTTP_PROXY` environment variables where a proxy is needed.

## Running the pipeline

Run the scripts from `analysis/` in the order below (`python -X utf8 <script>`; R scripts with `Rscript <script>`). Arrows mark direct dependencies within a stage; every stage uses the outputs of the stages above it.

1. **Data preparation**: 54 (Earth Engine export/download, `WU_DOMAIN=conus` or `global`), 58 (`fetch`, `export_tc`, `aggregate`, `export_other`, `merge`), 62, 89, 113 (with `gfc_fire_other_worker.py`), 73, 74, 57a_export_carb.R, 34, 49, 63, 77, 119a, 120a, 64 -> 65 -> 72, 91_inla_prepare, 106, 84, 53, 133a -> 133b, 138a.
2. **Hazard**: 78, 82, 52, 85, 87, 86, 68 -> 76 -> 117a, 105_cox_prepare -> 105_cox_fit.R -> 105_cox_pilot -> 105b_cox_floor, 95, 55 (`WU_DOMAIN=global`, argument `gfw`) -> 55b_wu_replica_stats.
3. **Dependence**: 59, 60, 67, 70, 91_inla_fit.R -> 92, 94, 109, 61, 115a, 115b, 83, 81, 79 -> 79b, 130 -> 130b (threshold calibration for persistent shocks) -> 140 `like` (posterior of the persistence phi), 133c, 134.
4. **Loss distribution**: 28 (with `psi_feedback.py`), 66 (executes parts of 24, 28 and 31), 69, 88.
5. **Optimisation and uncertainty**: 96, 90, 100, 112, 114, 122, 97, 104_uncertainty_bootstrap (with 104_cox_boot.R), 108, then 131 -> 140 `mix` (posterior-predictive scenario set) -> 132, 135, 137 (phi drawn from the posterior of 140).
6. **Registry protocols**: 19_project_scale.R, 36_g10_protocol.R, 99 -> 121 -> 93 -> 102, 138, fig_results_compute. 99 and 121 use the pilot cells of 88 and run after the hazard stage; 93 reads the NFHL ratings of 121.
7. **Validation**: 35, 80 -> 80b_au_undercoverage, 110, 111, 98, 101, 136, 77 -> 155 -> 154 (Mediterranean forests, EFFIS 2000-2025, at least ten training years; 155 takes the path of the 2000-2015 extract as its argument).
8. **Applications**: 103, 107, 116 -> 117 -> 118, 119 -> 120.
8b. **Main dependence configuration everywhere** (t copula, year by year, independent years, shared multiplier): 142 (pilot: term structure, marginal contributions, H3b, attainable confidence, tier-five test, cross-mechanism correlation), 143 (t copula of each continental region) -> 144 (multi-region portfolio) -> 145 (with land-use conversion) -> 146 (albedo and carbon density), 151 (regional costs), 152 (salvage logging in Europe); 147 (applications), 148 (registry retrospective test), 149 (premium under SSP1-2.6), 150 (rebalancing), 153 (retrospective test of the spatial model). 148, 150 and 153 are scripts 102, 107 and 111 with the scenarios of the main configuration; 146, 151 and 152 run scripts 119, 120 and 118 on the scenarios of 145.
9. **Figures**: `fig_ms_1.py` to `fig_ms_5.py` draw Figs. 1-5 of the article and `fig_ed_1.py` to `fig_ed_12.py` the Extended Data and Supplementary figures (written as `Fig<n>` and `ED_Fig<n>` to `out/fig_ms/`, PDF and PNG at 600 or 1,200 dpi; `ED_Fig12`, `5`, `9`, `8`, `7`, `2`, `3`, `4`, `6` and `1` are Extended Data Figs. 1-10 of the article in that order, and `ED_Fig10` is Supplementary Fig. 1); `fig_ed_2.py` to `fig_ed_4.py` import map and bar helpers from `fig_ed_1.py` and `fig_ed_2.py`, and `fig_ed_11.py` uses `fig_retro_maps.py`. Fig. 5 of the article is drawn by `fig_ms_5_med3.py`, which adds the Mediterranean series panel and uses the series panel of `fig_ms_5.py` (the two-panel version, which writes the same name; run `fig_ms_5_med3.py` after it). Supplementary Fig. 2 is drawn by `fig_ed_11_med.py` (`SI_Fig2`), which adds the Mediterranean row to `fig_ed_11.py` (`ED_Fig11`, California and Australia only). They read the arrays and summaries of the stages above. The earlier figure scripts fig_results_a to fig_results_f, fig_global_maps and 39b_bridge_en are kept; `fig_results_compute.py` writes `out/wu/fig_results.npz`, which `fig_ed_6.py`, `fig_ed_8.py` and `fig_ed_9.py` read. fig_numbers prints the numbers quoted in the figure captions and text. `fig_style.py` and `fig_ms_style.py` hold the shared figure styles.

Drivers:

- `run_58_global.sh`: global Earth Engine export of the "other" group, merge (58) and the random-forest replica (55 `gfw`). Requires `EE_PROJECT`.
- `run_cox_rerun.sh`: reruns the scripts that depend on the pilot hazard (90, 93, 97, 98, 100, 102, fig_results_compute, 103, 104 with 200 replicates) with `PILOT_HAZARD=cox_floor`; `run_cox_rerun.ps1` is the PowerShell variant used for the earlier `PILOT_HAZARD=cox` run (90, 93, 97, 98, 100, 101, 102, fig_results_compute, 103). `PILOT_HAZARD` selects `cox_floor` (default in 90), `cox_halffloor`, `cox` or `shrunk`.
- `run_116.sh`, `run_117.sh` (waits for `fetch_luh2_aim.sh`, logged to `out/log_fetch_aim.txt`, then runs 117a and 117), `run_122.sh`.
- `run_r1.sh`: the analyses that follow the tail-dependence fit 130 (130b, 140 `like`, 131 with all engine configurations including the persistent year-by-year nodes, 140 `mix`, 132, 135, 138, 137 with 96 members).

All drivers take the interpreter from the `PY` environment variable (default `python`).

Command-line inputs:

- `Rscript 91_inla_fit.R [max_edge_km] [probit|cloglog]`: the default (60, probit) is read by 92; `60 cloglog` is read by 95.
- `Rscript 105_cox_fit.R <response> <last_train_year> <max_edge_km> <covs>` with response `ev_fire`, `ev_other`, `ev_any1`, `sev_fire`, `sev_other`, mesh edge 60 km and covariates `none`, `clim` or `climwhp` (`climlf` is also accepted). The last training year is 2022 (full record) or 2015 (out-of-sample test) for 105_cox_pilot, 101 and 136; 102, 107 and 111 also read ex-ante fits for earlier last years (see their calls to `rate()` and `freq_prob()` of 105_cox_pilot). Each run writes `out/wu/cox_<response>_<last>_60_<covs>_{fixed,u,year}.csv`.
- `133a_mtbs_grid.py --ref out/wu/pacific_fire_other_16km.npz --perims <mtbs_perims_DD.shp> --states <cb_2023_us_state_500k.shp> --sev-dir ../mtbs_raw/sev_tiles --fetch --out out/wu/pacific_mtbs_16km_part.npz`, then `133b_ads_grid.py --ref out/wu/pacific_fire_other_16km.npz --gdb <CONUS_Region5_AllYears.gdb> --gdb <CONUS_Region6_AllYears.gdb> --states <same shapefile> --mtbs out/wu/pacific_mtbs_16km_part.npz --out out/wu/pacific_mtbs_ads_16km.npz` (read by 133c).
- `138a_carb_29_projects.py <arboc_issuance.xlsx> ../protocols/inputs/badgley_db/forest-offsets-database-v1.0.csv out/wu/carb_projects_116.csv out/wu/carb_29_projects_issuance.csv` (read by 138).
- Other switches: `PSI_FEEDBACK=0` drops the carbon-climate feedback in 69, 83 and 88; the paper figures were rendered with `FIG_DIR=<folder> FIG_NOTES=0 FIG_FS=1.5` (see `fig_style.save`); `MS_FIG_DIR` sets the output folder of `fig_ms_style.save` (default `out/fig_ms`).

Manual step: the column `lf` of `out/wu/cox_pacific.csv`, used by 105_cox_pilot and the `climlf` runs of 105_cox_fit.R, is not written by 105_cox_prepare. It is the per-cell standardised log LANDFIRE hazard: take `out/wu/landfire_hazard.npy` from 106, replace missing cells by the median, take the log, subtract the mean and divide by the population standard deviation across the 1,803 cells, and append it to every year of the cell.

## Software

- Python 3.12 with the packages in `requirements.txt` (the versions used for the paper). `eccodes` needs the ecCodes C library; the `rasterio` and `pyogrio` wheels include GDAL.
- R 4.6.1 with the packages in `R_packages.txt` (INLA from https://www.r-inla.org).
- Bash (Linux, macOS or Git Bash on Windows) for the `*.sh` scripts; `curl`, `unzip` and Node.js (for reading the Zenodo metadata in `fetch_anderegg.sh`, `fetch_efda.sh`, `fetch_gfed5.sh`, `refetch_*.sh`).

## Code availability

All analysis code is in this repository. The scripts write their results to `analysis/out/` (text summaries `out/summary_*.txt`, intermediate data in `out/wu/`, figures in `out/fig/`) and logs to `analysis/log/`; none of these outputs are included. The raw data are available from the sources listed above.

## License

MIT, see `LICENSE`.
