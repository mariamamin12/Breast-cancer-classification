from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

FeatureValue = Annotated[
    float,
    Field(strict=True, ge=0, allow_inf_nan=False),
]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    mean_radius: FeatureValue = Field(alias="mean radius")
    mean_texture: FeatureValue = Field(alias="mean texture")
    mean_perimeter: FeatureValue = Field(alias="mean perimeter")
    mean_area: FeatureValue = Field(alias="mean area")
    mean_smoothness: FeatureValue = Field(alias="mean smoothness")
    mean_compactness: FeatureValue = Field(alias="mean compactness")
    mean_concavity: FeatureValue = Field(alias="mean concavity")
    mean_concave_points: FeatureValue = Field(alias="mean concave points")
    mean_symmetry: FeatureValue = Field(alias="mean symmetry")
    mean_fractal_dimension: FeatureValue = Field(alias="mean fractal dimension")
    radius_error: FeatureValue = Field(alias="radius error")
    texture_error: FeatureValue = Field(alias="texture error")
    perimeter_error: FeatureValue = Field(alias="perimeter error")
    area_error: FeatureValue = Field(alias="area error")
    smoothness_error: FeatureValue = Field(alias="smoothness error")
    compactness_error: FeatureValue = Field(alias="compactness error")
    concavity_error: FeatureValue = Field(alias="concavity error")
    concave_points_error: FeatureValue = Field(alias="concave points error")
    symmetry_error: FeatureValue = Field(alias="symmetry error")
    fractal_dimension_error: FeatureValue = Field(alias="fractal dimension error")
    worst_radius: FeatureValue = Field(alias="worst radius")
    worst_texture: FeatureValue = Field(alias="worst texture")
    worst_perimeter: FeatureValue = Field(alias="worst perimeter")
    worst_area: FeatureValue = Field(alias="worst area")
    worst_smoothness: FeatureValue = Field(alias="worst smoothness")
    worst_compactness: FeatureValue = Field(alias="worst compactness")
    worst_concavity: FeatureValue = Field(alias="worst concavity")
    worst_concave_points: FeatureValue = Field(alias="worst concave points")
    worst_symmetry: FeatureValue = Field(alias="worst symmetry")
    worst_fractal_dimension: FeatureValue = Field(alias="worst fractal dimension")


class PredictionResponse(BaseModel):
    predicted_class: int
    label: str
    score: float | None = Field(default=None, ge=0, le=1)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
