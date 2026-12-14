from datetime import datetime, timezone

import yaml
from pydantic import BaseModel, ConfigDict, Field

from configs.paths import DataPathConfig

path_config = DataPathConfig()

with open(path_config.schemas_api, "r") as f:
    api_config = yaml.safe_load(f)["api"]


class AstroObservationInput(BaseModel):
    """
    Validation scheme for a single astronomical photometric observation.
    """

    u: float = Field(
        ...,
        ge=api_config["band_min_value"],
        le=api_config["band_max_value"],
        description="Ultraviolet band magnitude (u)",
    )
    g: float = Field(
        ..., ge=api_config["band_min_value"], le=api_config["band_max_value"], description="Green band magnitude (g)"
    )
    r: float = Field(
        ..., ge=api_config["band_min_value"], le=api_config["band_max_value"], description="Red band (r) magnitude"
    )
    i: float = Field(
        ...,
        ge=api_config["band_min_value"],
        le=api_config["band_max_value"],
        description="Near-infrared band magnitude (i)",
    )
    z: float = Field(
        ..., ge=api_config["band_min_value"], le=api_config["band_max_value"], description="Infrared band magnitude (z)"
    )

    redshift: float = Field(
        ...,
        ge=api_config["redshift_min_value"],
        le=api_config["redshift_max_value"],
        description="Redshift spectrum (redshift z)",
    )

    target_class: str | None = Field(
        default=None,
        alias="class",
        description="Actual label of the celestial object, if known (e.g., GALAXY, STAR, QSO)",
    )

    obj_ID: float = Field(
        default=api_config["float_default_value"],
        description="Identification number of the celestial object in the catalog",
    )
    alpha: float = Field(
        default=api_config["float_default_value"], description="Right ascension (celestial coordinates)"
    )
    delta: float = Field(default=api_config["float_default_value"], description="Declination (celestial coordinates)")
    run_ID: int = Field(
        default=api_config["int_default_value"], description="Number of the run of the photometric scan"
    )
    rerun_ID: int = Field(
        default=api_config["int_default_value"], description="Number of the re-run of the reprocessing"
    )
    cam_col: int = Field(default=api_config["int_default_value"], description="Column of the optical camera (1-6)")
    field_ID: int = Field(
        default=api_config["int_default_value"], description="Identification number of the observation field"
    )
    spec_obj_ID: float = Field(
        default=api_config["float_default_value"], description="Unique identifier of the optical spectrum"
    )
    plate: int = Field(default=api_config["int_default_value"], description="Number of the spectrograph plate")
    MJD: int = Field(default=api_config["int_default_value"], description="Modified Julian Date (observation date)")
    fiber_ID: int = Field(
        default=api_config["int_default_value"], description="Identification number of the optical fiber"
    )

    model_config = ConfigDict(populate_by_name=True, extra="ignore", json_schema_extra=api_config["json_schema_extra"])


class AstroObservationBatchInput(BaseModel):
    """
    Validation scheme for a batch of astronomical photometric observations.
    """

    batch_list: list[AstroObservationInput] = Field(
        ...,
        min_length=api_config["min_length_batch_size"],
        max_length=api_config["max_length_batch_size"],
        description="List of astronomical observations to be classified "
        f"(from {api_config['min_length_batch_size']} to {api_config['max_length_batch_size']} items)",
    )


class PredictionOutput(BaseModel):
    """
    Validation scheme for the output of a single astronomical observation prediction.
    """

    proba_prediction: float = Field(
        ...,
        le=1.0,
        ge=0.0,
        description="Probability associated with the predicted class for the provided celestial object.",
    )
    prediction: str = Field(
        ..., description="Predicted class for the provided celestial object (e.g., GALAXY, STAR, QSO)."
    )
    prediction_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Timestamp UTC of the prediction."
    )
    actual_class: str | None = Field(
        default=None,
        description="Actual class of the celestial object, if known (e.g., GALAXY, STAR, QSO).",
    )
    model_name: str = Field(default="Classification_Astro_Model", description="Name of the model used for prediction.")
    model_version: str = Field(..., description="Version of the model used for the prediction.")


class BatchPredictionOutput(BaseModel):
    total_processed: int = Field(..., description="Total number of observations processed.")
    predictions: list[PredictionOutput] = Field(
        ...,
        min_length=api_config["min_length_batch_size"],
        max_length=api_config["max_length_batch_size"],
        description="List of predictions for the provided astronomical observations "
        f"(from {api_config['min_length_batch_size']} to {api_config['max_length_batch_size']} items)",
    )


class HealthOutput(BaseModel):
    status: str = Field(..., description="Health status of the API (e.g., 'healthy', 'unhealthy').")
    model_loaded: bool = Field(
        ..., description="Indicates if the ML model is loaded in memory and ready for inference."
    )
    model_name: str = Field(..., description="Name of the registered model.")
    model_version: str = Field(..., description="Version of the model in use.")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Timestamp UTC of the health check."
    )
