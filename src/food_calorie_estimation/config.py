from pathlib import Path
from typing import Any, Literal, overload

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictConfig(BaseModel):
    """Base configuration that rejects misspelled or undocumented fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitConfig(StrictConfig):
    train: float = Field(gt=0, lt=1)
    validation: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def fractions_sum_to_one(self) -> "SplitConfig":
        if abs(self.train + self.validation + self.test - 1.0) > 1e-9:
            raise ValueError("train, validation, and test fractions must sum to 1.0")
        return self


class FpbSourceConfig(StrictConfig):
    """Food Portion Benchmark: YOLO boxes with measured grams, no scale reference."""

    raw_root: Path
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    processed_path: Path
    # Raw FPB class name -> canonical class name (to merge with or separate from other sources).
    class_aliases: dict[str, str] = Field(default_factory=dict)


class Food101SourceConfig(StrictConfig):
    """Food-101 (ETH Zurich, Hugging Face parquet shards): one dish per photo, a class label, no box or mass.

    It widens the classifier's vocabulary only; the image regressor weighs its dishes like any plate.
    """

    raw_root: Path
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    processed_path: Path
    images_dir: Path
    # Shard paths relative to `raw_root`: Food-101 train shards feed train/validation, its test shards our test.
    train_shards: tuple[str, ...] = Field(min_length=1)
    test_shards: tuple[str, ...] = Field(min_length=1)
    max_train_images_per_class: int = Field(ge=2)
    max_test_images_per_class: int = Field(ge=1)
    class_aliases: dict[str, str] = Field(default_factory=dict)


class DataConfig(StrictConfig):
    dataset_name: str = Field(min_length=1)
    raw_root: Path
    images_dir: Path
    annotations_dir: Path
    energy_density_path: Path
    processed_path: Path
    seed: int = Field(ge=0)
    minimum_class_size: int = Field(ge=2)
    fpb: FpbSourceConfig | None = None
    food101: Food101SourceConfig | None = None


class ExperimentConfig(StrictConfig):
    run_name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    seed: int = Field(ge=0)
    interval_level: float = Field(gt=0, lt=1)
    n_simulations: int = Field(ge=1)
    splits: SplitConfig


class ClassifierSettings(StrictConfig):
    """Settings for the lightweight, reproducible image classifier baseline."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    input_size: int = Field(ge=16)
    unknown_class_policy: str = Field(pattern=r"^retain_unknown_mass$")


class CalorieModelSettings(StrictConfig):
    """Reserved validated settings for the next calorie-distribution stage."""

    distribution: str = Field(min_length=1)
    small_class_policy: str = Field(min_length=1)
    minimum_class_size: int = Field(ge=2)


class BackboneSettings(StrictConfig):
    """Frozen pretrained feature extractor, pinned to an exact revision."""

    name: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    input_size: int = Field(ge=14)
    crop_margin: float = Field(ge=0, le=1)


class PortionModelSettings(StrictConfig):
    """Settings for the image-conditional class + mass model on frozen embeddings."""

    version: str = Field(min_length=1)
    backbone: BackboneSettings
    features_path: Path
    classifier_inverse_regularization: float = Field(gt=0)
    geometry_penalty: float = Field(ge=0)
    class_penalty: float = Field(ge=0)
    embedding_penalty: float = Field(ge=0)
    cross_validation_folds: int = Field(ge=2)
    energy_density_cv: float = Field(ge=0, lt=1)
    # Spread for classes whose energy density is a proxy from a similar food (`approximate: true`).
    approximate_energy_density_cv: float = Field(default=0.25, ge=0, lt=1)
    # Splits used to fit the frozen artifact; calibration is cross-fitted inside them.
    fit_splits: tuple[Literal["train", "validation"], ...] = Field(min_length=1)
    # Shrinkage of class-specific mass residuals towards the pooled ones, in source groups.
    class_residual_prior_groups: float = Field(ge=0)
    # Weighed source whose image mass regressor weighs classes that were never weighed (recognition-only).
    unweighed_class_mass_source: str | None = None
    # `per_source`: one image mass regressor per weighed source, blended by class probability.
    # `shared`: a single regressor fitted on every weighed row; the source is a training detail only.
    mass_heads: Literal["per_source", "shared"] = "per_source"


class DetectorSettings(StrictConfig):
    """Food and reference-coin detector: a small head on the portion model's frozen backbone."""

    version: str = Field(min_length=1)
    input_size: int = Field(ge=14)
    width: int = Field(ge=8)
    tokens_path: Path
    max_train_frames: int = Field(ge=1)
    max_validation_frames: int = Field(ge=1)
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    nms_iou: float = Field(gt=0, lt=1)


class ModelConfig(StrictConfig):
    """Model configuration used by the vision and calorie-model pipelines."""

    classifier: ClassifierSettings
    calorie_model: CalorieModelSettings
    portion_model: PortionModelSettings | None = None
    detector: DetectorSettings | None = None


@overload
def load_yaml_config(path: str | Path, model: type[DataConfig]) -> DataConfig: ...


@overload
def load_yaml_config(path: str | Path, model: type[ExperimentConfig]) -> ExperimentConfig: ...


@overload
def load_yaml_config(path: str | Path, model: type[ModelConfig]) -> ModelConfig: ...


def load_yaml_config(path: str | Path, model: type[StrictConfig]) -> StrictConfig:
    """Read a YAML mapping and validate it against a configuration model."""

    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        data: Any = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration at {config_path} must be a YAML mapping")
    return model.model_validate(data)
