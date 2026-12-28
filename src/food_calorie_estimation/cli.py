import argparse
import json
from pathlib import Path

from food_calorie_estimation.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    load_yaml_config,
)
from food_calorie_estimation.pipelines.compare_models import compare_models
from food_calorie_estimation.pipelines.estimate_calories import estimate_calories
from food_calorie_estimation.pipelines.evaluate_calories import evaluate_calories
from food_calorie_estimation.pipelines.evaluate_photo import evaluate_photo
from food_calorie_estimation.pipelines.evaluate_portion import evaluate_portion
from food_calorie_estimation.pipelines.extract_features import extract_features, portion_settings
from food_calorie_estimation.pipelines.generate_figures import generate_figures
from food_calorie_estimation.pipelines.predict_image import predict_image
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.pipelines.prepare_data import prepare_data
from food_calorie_estimation.pipelines.train_detector import train_detector
from food_calorie_estimation.pipelines.train_portion import audit_splits, train_portion
from food_calorie_estimation.pipelines.train_vision import train_vision

_PORTION_ARTIFACT = Path("artifacts/models/portion-model.json")
_DETECTOR_ARTIFACT = Path("artifacts/models/food-detector.json")


def _box(value: str) -> tuple[float, float, float, float]:
    """Parse an `xmin,ymin,xmax,ymax` pixel box."""

    try:
        xmin, ymin, xmax, ymax = (float(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("a box must be xmin,ymin,xmax,ymax") from error
    if xmax <= xmin or ymax <= ymin:
        raise argparse.ArgumentTypeError("a box needs xmax > xmin and ymax > ymin")
    return xmin, ymin, xmax, ymax


def _add_portion_commands(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    features = subparsers.add_parser("extract-features", help="embed food crops and frames with the frozen backbone")
    fit = subparsers.add_parser("fit-portion", help="fit the class + portion-mass model on cached embeddings")
    evaluate = subparsers.add_parser("evaluate-portion", help="evaluate the frozen portion model on the test split")
    audit = subparsers.add_parser("audit-splits", help="verify split isolation without loading a model")
    audit.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    for parser in (features, fit, evaluate, audit):
        parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
        parser.add_argument("--model", type=Path, default=Path("configs/model.yaml"))
    features.add_argument("--batch-size", type=int, default=32)
    cv = evaluate.add_mutually_exclusive_group()
    cv.add_argument("--research-all-cv", action="store_true", help="include locked test portions in research CV")
    cv.add_argument("--skip-cross-validation", action="store_true", help="score the test splits only")
    for parser in (fit, evaluate):
        parser.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
        parser.add_argument("--artifact", type=Path, default=_PORTION_ARTIFACT)
    fit.add_argument("--probabilities", type=Path, default=Path("artifacts/runs/portion-class-probabilities.parquet"))
    fit.add_argument("--metrics", type=Path, default=Path("artifacts/runs/portion-validation.json"))
    evaluate.add_argument("--predictions", type=Path, default=Path("artifacts/runs/portion-test-predictions.parquet"))
    evaluate.add_argument("--output", type=Path, default=Path("artifacts/runs/portion-test-metrics.json"))
    detector = subparsers.add_parser("fit-detector", help="fit the food / coin detector on frozen patch tokens")
    detector.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    detector.add_argument("--model", type=Path, default=Path("configs/model.yaml"))
    detector.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    detector.add_argument("--artifact", type=Path, default=_DETECTOR_ARTIFACT)
    detector.add_argument("--metrics", type=Path, default=Path("artifacts/runs/detector-validation.json"))
    for writer in (features, detector):
        writer.add_argument(
            "--rebuild-cache", action="store_true", help="replace the cache after successful extraction"
        )
    photo = subparsers.add_parser("evaluate-photo", help="evaluate detector + portion model on held-out frames")
    photo.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    photo.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    photo.add_argument("--artifact", type=Path, default=_PORTION_ARTIFACT)
    photo.add_argument("--detector", type=Path, default=_DETECTOR_ARTIFACT)
    photo.add_argument("--predictions", type=Path, default=Path("artifacts/runs/photo-test-predictions.parquet"))
    photo.add_argument("--output", type=Path, default=Path("artifacts/runs/photo-test-metrics.json"))
    photo.add_argument("--max-frames", type=int, help="score a seeded random subset of the held-out frames")
    predict = subparsers.add_parser(
        "predict-portion", help="list the foods on a photo with mass and calories per item and in total"
    )
    predict.add_argument("--detector", type=Path, default=_DETECTOR_ARTIFACT, help="used when no boxes are given")
    predict.add_argument("--no-detector", action="store_true", help="treat the whole frame as one food item")
    predict.add_argument("image", type=Path, nargs="+", help="one image, or several views of one food item")
    predict.add_argument("--artifact", type=Path, default=_PORTION_ARTIFACT)
    predict.add_argument("--annotation", type=Path, nargs="+", help="VOC XML per image (food boxes and the coin)")
    predict.add_argument("--food-box", type=_box, action="append", help="xmin,ymin,xmax,ymax; repeat per food item")
    predict.add_argument("--coin-box", type=_box, help="xmin,ymin,xmax,ymax of the one-yuan reference coin")
    predict.add_argument("--simulations", type=int, default=10_000)
    predict.add_argument("--interval", type=float, default=0.90)
    predict.add_argument("--seed", type=int, default=42)
    predict.add_argument("--top-k", type=int, default=3)
    predict.add_argument("--output", type=Path)


def _run_portion_command(args: argparse.Namespace) -> bool:
    if args.command == "predict-portion":
        prediction = predict_portion(
            args.image,
            args.artifact,
            args.simulations,
            args.interval,
            args.seed,
            args.food_box,
            args.coin_box,
            args.annotation,
            args.top_k,
            detector_path=None if args.no_detector or not args.detector.is_file() else args.detector,
        )
        rendered = json.dumps(prediction, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(f"{rendered}\n", encoding="utf-8")
        print(rendered)
        return True
    if args.command not in {
        "audit-splits",
        "extract-features",
        "fit-portion",
        "evaluate-portion",
        "fit-detector",
        "evaluate-photo",
    }:
        return False
    data_config = load_yaml_config(args.data, DataConfig)
    if args.command == "evaluate-photo":
        experiment = load_yaml_config(args.experiment, ExperimentConfig)
        evaluate_photo(
            data_config, experiment, args.artifact, args.detector, args.predictions, args.output, args.max_frames
        )
        print(f"Held-out photo metrics: {args.output}")
        return True
    model_config = load_yaml_config(args.model, ModelConfig)
    if args.command == "extract-features":
        path = extract_features(data_config, model_config, args.batch_size, rebuild_cache=args.rebuild_cache)
        print(f"Feature store: {path}")
        return True
    experiment = load_yaml_config(args.experiment, ExperimentConfig)
    if args.command == "audit-splits":

        try:
            print(
                json.dumps(
                    audit_splits(data_config, portion_settings(model_config), experiment.seed), indent=2, sort_keys=True
                )
            )
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(f"Cannot audit processed observations: {error}") from error
        return True
    if args.command == "fit-detector":
        train_detector(
            data_config, model_config, experiment.seed, args.artifact, args.metrics, rebuild_cache=args.rebuild_cache
        )
        print(f"Detector: {args.artifact} (+ {args.artifact.with_suffix('.npz').name})")
        print(f"Validation metrics: {args.metrics}")
        return True
    if args.command == "fit-portion":
        train_portion(data_config, model_config, experiment, args.artifact, args.probabilities, args.metrics)
        print(f"Portion model: {args.artifact} (+ {args.artifact.with_suffix('.npz').name})")
        print(f"Validation metrics: {args.metrics}")
        return True
    evaluate_portion(
        data_config,
        model_config,
        experiment,
        args.artifact,
        args.predictions,
        args.output,
        cross_validation=not args.skip_cross_validation,
        all_data_cv=args.research_all_cv,
    )
    print(f"Held-out portion metrics: {args.output}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Food calorie estimation tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate-config", help="validate a YAML config")
    validate_parser.add_argument("path", type=Path)
    validate_parser.add_argument("--kind", choices=("data", "experiment", "model"), required=True)
    prepare_parser = subparsers.add_parser("prepare-data", help="audit and prepare source data")
    prepare_parser.add_argument("--config", type=Path, required=True)
    prepare_parser.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    prepare_parser.add_argument("--audit", type=Path, default=Path("artifacts/runs/data-audit.json"))
    prepare_parser.add_argument("--splits", type=Path, default=Path("artifacts/runs/split-assignments.csv"))
    vision_parser = subparsers.add_parser("fit-vision", help="fit the image classifier and validation-only calibration")
    vision_parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    vision_parser.add_argument("--model", type=Path, default=Path("configs/model.yaml"))
    vision_parser.add_argument("--artifact", type=Path, default=Path("artifacts/models/vision-baseline.json"))
    calorie_parser = subparsers.add_parser("estimate-calories", help="estimate calories with Monte Carlo")
    calorie_parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    calorie_parser.add_argument("--model", type=Path, default=Path("configs/model.yaml"))
    calorie_parser.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    calorie_parser.add_argument(
        "--probabilities", type=Path, default=Path("artifacts/runs/class-probabilities.parquet")
    )
    calorie_parser.add_argument("--output", type=Path, default=Path("artifacts/runs/calorie-estimates.parquet"))
    calorie_parser.add_argument("--artifact", type=Path, default=Path("artifacts/models/calorie-empirical.json"))
    evaluation_parser = subparsers.add_parser(
        "evaluate-calories", help="evaluate calorie estimates on the held-out test split"
    )
    evaluation_parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    evaluation_parser.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    evaluation_parser.add_argument("--estimates", type=Path, default=Path("artifacts/runs/calorie-estimates.parquet"))
    evaluation_parser.add_argument("--output", type=Path, default=Path("artifacts/runs/calorie-test-metrics.json"))
    comparison_parser = subparsers.add_parser("compare-models", help="compare M1/M2/M3 on the held-out test split")
    comparison_parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    comparison_parser.add_argument("--model", type=Path, default=Path("configs/model.yaml"))
    comparison_parser.add_argument("--experiment", type=Path, default=Path("configs/experiment.yaml"))
    comparison_parser.add_argument(
        "--probabilities", type=Path, default=Path("artifacts/runs/class-probabilities.parquet")
    )
    comparison_parser.add_argument(
        "--predictions", type=Path, default=Path("artifacts/runs/calorie-model-predictions.parquet")
    )
    comparison_parser.add_argument("--output", type=Path, default=Path("artifacts/runs/model-comparison.json"))
    prediction_parser = subparsers.add_parser("predict", help="predict calories for one image using frozen artifacts")
    prediction_parser.add_argument("image", type=Path)
    prediction_parser.add_argument(
        "--vision-artifact", type=Path, default=Path("artifacts/models/vision-baseline.json")
    )
    prediction_parser.add_argument(
        "--calorie-artifact", type=Path, default=Path("artifacts/models/calorie-empirical.json")
    )
    prediction_parser.add_argument("--simulations", type=int, default=10_000)
    prediction_parser.add_argument("--interval", type=float, default=0.90)
    prediction_parser.add_argument("--seed", type=int, default=42)
    prediction_parser.add_argument("--top-k", type=int, default=3)
    prediction_parser.add_argument("--output", type=Path)
    figures_parser = subparsers.add_parser("generate-figures", help="generate diagnostics from frozen artifacts")
    figures_parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    figures_parser.add_argument(
        "--probabilities", type=Path, default=Path("artifacts/runs/class-probabilities.parquet")
    )
    figures_parser.add_argument(
        "--predictions", type=Path, default=Path("artifacts/runs/calorie-model-predictions.parquet")
    )
    figures_parser.add_argument("--metrics", type=Path, default=Path("artifacts/runs/model-comparison.json"))
    figures_parser.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    vision_parser.add_argument("--probabilities", type=Path, default=Path("artifacts/runs/class-probabilities.parquet"))
    vision_parser.add_argument("--metrics", type=Path, default=Path("artifacts/runs/vision-validation.json"))
    _add_portion_commands(subparsers)
    args = parser.parse_args()

    if _run_portion_command(args):
        return

    if args.command == "predict":
        prediction = predict_image(
            args.image,
            args.vision_artifact,
            args.calorie_artifact,
            args.simulations,
            args.interval,
            args.seed,
            args.top_k,
        )
        rendered = json.dumps(prediction, indent=2, sort_keys=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(f"{rendered}\n", encoding="utf-8")
        print(rendered)
        return

    if args.command == "generate-figures":
        data_config = load_yaml_config(args.data, DataConfig)
        generated = generate_figures(
            data_config,
            args.probabilities,
            args.predictions,
            args.metrics,
            args.output_dir,
        )
        print(f"Generated {len(generated)} figures in {args.output_dir}")
        return

    if args.command == "validate-config":
        if args.kind == "data":
            load_yaml_config(args.path, DataConfig)
        elif args.kind == "experiment":
            load_yaml_config(args.path, ExperimentConfig)
        else:
            load_yaml_config(args.path, ModelConfig)
        print(f"Valid {args.kind} configuration: {args.path}")
        return

    if args.command == "prepare-data":
        config = load_yaml_config(args.config, DataConfig)
        experiment = load_yaml_config(args.experiment, ExperimentConfig)
        prepare_data(config, experiment, args.audit, args.splits)
        print(f"Prepared observations: {config.processed_path}")
        print(f"Data audit: {args.audit}")
        print(f"Eligible split assignments: {args.splits}")
        return

    data_config = load_yaml_config(args.data, DataConfig)
    if args.command == "evaluate-calories":
        experiment = load_yaml_config(args.experiment, ExperimentConfig)
        evaluate_calories(data_config, experiment, args.estimates, args.output)
        print(f"Held-out calorie metrics: {args.output}")
        return

    model_config = load_yaml_config(args.model, ModelConfig)
    if args.command == "compare-models":
        experiment = load_yaml_config(args.experiment, ExperimentConfig)
        compare_models(
            data_config,
            model_config,
            experiment,
            args.probabilities,
            args.predictions,
            args.output,
        )
        print(f"Frozen model comparison: {args.output}")
        print(f"Per-model test predictions: {args.predictions}")
        return
    if args.command == "estimate-calories":
        experiment = load_yaml_config(args.experiment, ExperimentConfig)
        estimate_calories(data_config, model_config, experiment, args.probabilities, args.output, args.artifact)
        print(f"Calorie estimates: {args.output}")
        return
    train_vision(data_config, model_config, args.artifact, args.probabilities, args.metrics)
    print(f"Vision artifact: {args.artifact}")
    print(f"Class probabilities: {args.probabilities}")
    print(f"Validation metrics: {args.metrics}")


if __name__ == "__main__":
    main()
