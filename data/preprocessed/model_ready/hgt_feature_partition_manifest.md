# HGT Feature Partition & Provenance Manifest
**Specification Reference**: `docs/HGT_Phase1_Weekly_Snapshot_Specification.md`
**Phase**: Phase 2.1 Final Feature/Target Partition

---

## 1. ADM1 Feature Column Classification

| Column Name | Partition Category | Domain / Group | Native Resolution | Leakage Status | Description |
|---|---|---|---|---|---|
| `snapshot_id` | **METADATA** | Temporal Index | Weekly ($t \in [0, 343]$) | Safe | Contiguous 0-indexed weekly snapshot ID |
| `week_start` | **METADATA** | Temporal Index | Weekly (Monday ISO) | Safe | Canonical week start timestamp |
| `adm1_id` | **METADATA** | Spatial Registry | ADM1 (168 units) | Safe | Canonical ADM1 ID from `adm1_reference.csv` |
| `country_iso3` | **METADATA** | Spatial Registry | National (4 countries) | Safe | Country ISO-3 code (`IN`, `VN`, `USA`, `NL`) |
| `adm1_name` | **METADATA** | Spatial Registry | ADM1 | Safe | Administrative region name |
| `area_km2` | **INPUT_FEATURE** | Spatial Static | Static | Safe | Geographical region area in square kilometers |
| `centroid_lat` | **INPUT_FEATURE** | Spatial Static | Static | Safe | Region geographic centroid latitude |
| `centroid_lon` | **INPUT_FEATURE** | Spatial Static | Static | Safe | Region geographic centroid longitude |
| `temperature_mean_c` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly mean 2m temperature (°C) |
| `temperature_min_c` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly minimum 2m temperature (°C) |
| `temperature_max_c` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly maximum 2m temperature (°C) |
| `dewpoint_mean_c` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly mean 2m dewpoint temperature (°C) |
| `precipitation_total_mm` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly total precipitation (mm) |
| `wind_speed_mean_ms` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly mean 10m wind speed (m/s) |
| `surface_pressure_mean_hpa` | **INPUT_FEATURE** | ERA5 Weather | ADM1 Weekly | Safe ($t \le \text{curr}$) | Weekly mean surface pressure (hPa) |
| `population` | **INPUT_FEATURE** | Demographics | ADM1 Annual (LOCF) | Safe | Human population count (step-broadcast) |
| `population_density_per_km2` | **INPUT_FEATURE** | Demographics | Derived (Annual) | Safe | Population density per km² |
| `poultry_population` | **INPUT_FEATURE** | Poultry Farm | ADM1 Static Census | Safe | Total poultry head count benchmark |
| `poultry_density_per_km2` | **INPUT_FEATURE** | Poultry Farm | ADM1 Static Census | Safe | Poultry density per km² |
| `livestock_poultry_population_count` | **INPUT_FEATURE** | Livestock Census | ADM1 Static Census | Safe | Total livestock head count benchmark |
| `livestock_poultry_population_density` | **INPUT_FEATURE** | Livestock Census | ADM1 Static Census | Safe | Livestock density per km² |
| `vet_outbreak_lag1w` | **INPUT_FEATURE** | Veterinary History | Weekly ($t-1$) | Safe ($t-1$) | Outbreak occurrence indicator at lag 1 week |
| `vet_outbreak_lag2w` | **INPUT_FEATURE** | Veterinary History | Weekly ($t-2$) | Safe ($t-2$) | Outbreak occurrence indicator at lag 2 weeks |
| `vet_outbreak_lag4w` | **INPUT_FEATURE** | Veterinary History | Weekly ($t-4$) | Safe ($t-4$) | Outbreak occurrence indicator at lag 4 weeks |
| `vet_outbreak_lag8w` | **INPUT_FEATURE** | Veterinary History | Weekly ($t-8$) | Safe ($t-8$) | Outbreak occurrence indicator at lag 8 weeks |
| `target_outbreak_occurred` | **TARGET** | Veterinary Outbreak | ADM1 Weekly ($t$) | Target Label | Primary prediction target (binary occurrence at $t$) |
| `vet_outbreak_count` | **EXCLUDED_LEAKING** | Veterinary Contemporaneous | Weekly ($t$) | **EXCLUDED (Leaking)** | Contemporaneous outbreak count at $t$ |
| `vet_cases` | **EXCLUDED_LEAKING** | Veterinary Contemporaneous | Weekly ($t$) | **EXCLUDED (Leaking)** | Contemporaneous cases count at $t$ |
| `vet_deaths` | **EXCLUDED_LEAKING** | Veterinary Contemporaneous | Weekly ($t$) | **EXCLUDED (Leaking)** | Contemporaneous deaths count at $t$ |
| `vet_animals_destroyed` | **EXCLUDED_LEAKING** | Veterinary Contemporaneous | Weekly ($t$) | **EXCLUDED (Leaking)** | Contemporaneous animals destroyed count at $t$ |

---

## 2. Country Feature Column Classification

| Column Name | Partition Category | Domain / Group | Native Resolution | Leakage Status | Description |
|---|---|---|---|---|---|
| `snapshot_id` | **METADATA** | Temporal Index | Weekly ($t \in [0, 343]$) | Safe | Contiguous 0-indexed weekly snapshot ID |
| `week_start` | **METADATA** | Temporal Index | Weekly (Monday ISO) | Safe | Canonical week start timestamp |
| `country_iso3` | **METADATA** | Spatial Registry | National (4 countries) | Safe | Country ISO-3 code (`IN`, `VN`, `USA`, `NL`) |
| `who_human_cases_lag1yr` | **INPUT_FEATURE** | WHO Human Clinical | Annual (Lag $Y-1$) | Safe ($Y-1$) | Confirmed human H5N1 cases in completed year $Y-1$ |
| `who_human_deaths_lag1yr` | **INPUT_FEATURE** | WHO Human Clinical | Annual (Lag $Y-1$) | Safe ($Y-1$) | Confirmed human H5N1 deaths in completed year $Y-1$ |
| `who_nl_structural_absence_flag` | **INPUT_FEATURE** | WHO Human Clinical | Static Categorical | Safe | Fixed indicator (1 for NL structural absence, 0 for others) |
