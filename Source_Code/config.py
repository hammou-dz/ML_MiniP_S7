"""Shared configuration for the whole project (binôme 9-10: Boosting XGBoost / LightGBM)."""
from pathlib import Path

SEED = 42                      # random_state used everywhere
BINOME_ID = "B09-10"

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "Data" / "raw" / "precision_agriculture_dataset.csv"   # original file, never modified
DATA = ROOT / "Data"
FIG = ROOT / "Results" / "Figures"
TAB = ROOT / "Results" / "Tables"
STD = ROOT / "Results" / BINOME_ID          # the instructor's standardized CSV files (results/BXX-YY/)
for d in (DATA, FIG, TAB, STD):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "environmental_condition"
TIMESTAMP = "timestamp"

# Audit metadata: kept in data_metadata.csv, never used as predictors.
METADATA_COLS = ["sensor_node_id", "field_zone", "latitude", "longitude"]

# IoT/device health columns: they describe the sensor, not the field.
DEVICE_COLS = ["battery_level_pct", "signal_strength_dbm", "sensor_status"]

# Columns removed for target leakage (decided in 01_clean_eda.py, see cleaning_decisions.csv).
LEAKAGE_COLS = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]

CATEGORICAL = ["crop_type", "growth_stage"]

NUMERIC = [
    "air_temperature_c", "relative_humidity_pct", "soil_temperature_c", "soil_moisture_pct",
    "soil_ph", "soil_ec_ds_m", "nitrogen_mg_kg", "phosphorus_mg_kg", "potassium_mg_kg",
    "atmospheric_pressure_hpa", "solar_radiation_w_m2", "light_intensity_lux", "wind_speed_m_s",
    "wind_direction_deg", "rainfall_mm", "leaf_wetness_pct", "co2_ppm", "evapotranspiration_mm",
]

FAMILY = {
    "air_temperature_c": "Environmental", "relative_humidity_pct": "Environmental",
    "soil_temperature_c": "Soil", "soil_moisture_pct": "Soil", "soil_ph": "Soil",
    "soil_ec_ds_m": "Soil", "nitrogen_mg_kg": "Soil", "phosphorus_mg_kg": "Soil",
    "potassium_mg_kg": "Soil", "atmospheric_pressure_hpa": "Atmospheric",
    "solar_radiation_w_m2": "Atmospheric", "light_intensity_lux": "Atmospheric",
    "wind_speed_m_s": "Atmospheric", "wind_direction_deg": "Atmospheric",
    "rainfall_mm": "Atmospheric", "leaf_wetness_pct": "Crop", "co2_ppm": "Atmospheric",
    "evapotranspiration_mm": "Crop", "crop_type": "Crop", "growth_stage": "Crop",
    "irrigation_status": "Irrigation", "irrigation_amount_l": "Irrigation",
    "water_flow_rate_l_min": "Irrigation", "battery_level_pct": "IoT",
    "signal_strength_dbm": "IoT", "sensor_status": "IoT", "sensor_node_id": "IoT",
    "field_zone": "Spatial", "latitude": "Spatial", "longitude": "Spatial",
    "timestamp": "Temporal", "row_id": "IoT", TARGET: "Target",
}
