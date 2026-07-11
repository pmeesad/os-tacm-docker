# OS-TACM Synthetic Data Dictionary

## `farm`
| Field | Type | Description |
|---|---|---|
| farm_id | string | Unique farm identifier |
| farm_name | string | Synthetic farm name |
| region | string | Agroecological region |
| province | string | Province or local area |
| farm_size_ha | float | Farm size in hectares |
| farming_type | string | smallholder, commercial, or cooperative |
| irrigation_type | string | drip, sprinkler, flood, or rainfed |
| created_at | datetime | Record creation timestamp |

## `field`
| Field | Type | Description |
|---|---|---|
| field_id | string | Unique field identifier |
| farm_id | string | Linked farm |
| crop | string | Crop grown in field |
| variety | string | Crop variety |
| area_ha | float | Field area |
| soil_type | string | clay, loam, sandy, or silty |
| slope_percent | float | Field slope |
| latitude | float | Field centroid latitude |
| longitude | float | Field centroid longitude |
| planting_date | date | Planting date |
| expected_harvest_date | date | Expected harvest date |

## `sensor_reading`
| Field | Type | Description |
|---|---|---|
| sensor_reading_id | string | Unique sensor reading |
| field_id | string | Linked field |
| timestamp | datetime | Reading timestamp |
| soil_moisture_pct | float | Soil moisture percentage |
| soil_temperature_c | float | Soil temperature |
| air_temperature_c | float | Air temperature |
| humidity_pct | float | Relative humidity |
| soil_ph | float | Soil pH |
| ec_ms_cm | float | Electrical conductivity |
| nitrogen_ppm | float | Nitrogen estimate |
| sensor_status | string | normal, warning, or faulty |

## `weather_daily`
| Field | Type | Description |
|---|---|---|
| weather_id | string | Unique weather record |
| region | string | Weather region |
| date | date | Weather date |
| rainfall_mm | float | Daily rainfall |
| forecast_rainfall_24h_mm | float | Forecast rainfall next 24 hours |
| min_temp_c | float | Minimum temperature |
| max_temp_c | float | Maximum temperature |
| avg_humidity_pct | float | Average humidity |
| wind_speed_kmh | float | Wind speed |
| evapotranspiration_mm | float | Estimated evapotranspiration |

## `crop_stage`
| Field | Type | Description |
|---|---|---|
| crop_stage_id | string | Unique stage record |
| field_id | string | Linked field |
| date | date | Observation date |
| days_after_planting | integer | Days since planting |
| crop_stage | string | seedling, vegetative, flowering, grain_fill, maturity |
| water_sensitivity | string | low, medium, high |
| nutrient_sensitivity | string | low, medium, high |

## `satellite_index`
| Field | Type | Description |
|---|---|---|
| satellite_index_id | string | Unique satellite record |
| field_id | string | Linked field |
| date | date | Image date |
| ndvi | float | Normalized Difference Vegetation Index |
| ndwi | float | Normalized Difference Water Index |
| canopy_cover_pct | float | Estimated canopy cover |
| surface_temperature_c | float | Surface temperature |
| cloud_flag | boolean | Whether image is cloud affected |
| vegetation_status | string | poor, moderate, good, stressed |

## `field_observation`
| Field | Type | Description |
|---|---|---|
| observation_id | string | Unique observation |
| field_id | string | Linked field |
| date | date | Observation date |
| observer_role | string | farmer, agronomist, extension_officer |
| disease_symptom | string | none, leaf_spot, mildew, blight |
| disease_severity | string | none, low, medium, high |
| pest_pressure | string | none, low, medium, high |
| weed_pressure | string | none, low, medium, high |
| notes | string | Free-text synthetic note |

## `ml_training_features`
Model-ready feature table created by Pandas joins and feature engineering.

Key target fields:

| Field | Type | Description |
|---|---|---|
| irrigation_needed_label | integer | 0/1 target for irrigation model |
| disease_risk_label | string | low, medium, high target for disease-risk model |

## `model_registry`
| Field | Type | Description |
|---|---|---|
| model_id | string | Model identifier |
| model_name | string | Model name |
| model_version | string | Version |
| target_variable | string | Prediction target |
| algorithm | string | Algorithm used |
| training_date | datetime | Training timestamp |
| training_data_snapshot | string | Data snapshot ID |
| accuracy | float | Accuracy metric |
| f1_score | float | F1-score metric |
| status | string | registered, deployed, retired |

## `recommendation`
| Field | Type | Description |
|---|---|---|
| recommendation_id | string | Unique recommendation |
| field_id | string | Linked field |
| date | date | Recommendation date |
| model_id | string | Model used |
| recommendation_type | string | irrigation or disease_risk |
| recommended_action | string | Suggested action |
| confidence | float | Model confidence |
| uncertainty_flag | string | low, medium, high |
| reason | string | Human-readable explanation |
| alternative_action | string | Alternative option |
| data_snapshot_id | string | Linked data snapshot |
| created_at | datetime | Creation timestamp |

## `decision_log`
| Field | Type | Description |
|---|---|---|
| decision_id | string | Unique decision |
| recommendation_id | string | Linked recommendation |
| user_role | string | farmer, agronomist, extension_officer |
| user_action | string | approved, revised, rejected, overridden |
| override_reason | string | Reason for override |
| comment | string | User comment |
| decision_timestamp | datetime | Decision timestamp |

## `outcome`
| Field | Type | Description |
|---|---|---|
| outcome_id | string | Unique outcome |
| field_id | string | Linked field |
| recommendation_id | string | Linked recommendation |
| date | date | Outcome observation date |
| water_used_mm | float | Water applied |
| disease_incidence_pct | float | Disease incidence |
| yield_estimate_ton_ha | float | Estimated yield |
| energy_used_kwh | float | Energy used |
| farmer_acceptance_score | integer | User acceptance rating, 1-5 |
| actual_result | string | improved, no_change, worsened |
