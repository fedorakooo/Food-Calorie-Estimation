import argparse
import json
import shutil
import socket
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from zipfile import BadZipFile


def check_port(port: int) -> None:
    if not 1 <= port <= 65535:
        raise SystemExit("ENV009 Choose PORT between 1 and 65535.")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"ENV009 Cannot bind 127.0.0.1:{port}. Choose another PORT. {error}") from error


def check_cache(name: str, revision: str) -> None:
    from huggingface_hub import try_to_load_from_cache

    def cached(filename: str) -> bool:
        return isinstance(try_to_load_from_cache(name, filename, revision=revision), str)

    if not cached("config.json") or not (cached("model.safetensors") or cached("pytorch_model.bin")):
        raise SystemExit(
            f"ENV007 Missing local backbone {name}@{revision}. "
            "Populate the Hugging Face cache with the pinned config and weights before starting."
        )


def metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"ENV004 Missing metadata: {path}. Provide a trained model and its weights.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("weights", ""), str):
            raise ValueError("expected a model object")
        return data
    except (OSError, ValueError) as error:
        raise SystemExit(f"ENV008 Invalid metadata in {path}: {error}") from error


def check_detector_weights(path: Path, config: dict[str, Any]) -> None:
    import numpy as np

    from food_calorie_estimation.vision.detector import DETECTOR_CLASSES, build_head

    try:
        if tuple(config["classes"]) != DETECTOR_CLASSES or set(config["thresholds"]) != set(DETECTOR_CLASSES):
            raise ValueError("unexpected detector classes or thresholds")
        if int(config["input_size"]) < 1 or not 0 < float(config["nms_iou"]) <= 1:
            raise ValueError("invalid input size or NMS threshold")
        head = build_head(int(config["hidden_size"]), int(config["width"]))
        expected = head.state_dict()
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) != set(expected) or any(arrays[k].shape != v.shape for k, v in expected.items()):
                raise ValueError("weights do not match the detector head")
    except (KeyError, TypeError, ValueError, RuntimeError, EOFError, BadZipFile, OSError) as error:
        raise SystemExit(f"ENV008 Invalid detector artifact {path}: {error}") from error


def check_artifacts(artifact: Path, detector: Path) -> None:
    model = metadata(artifact)
    if not model.get("weights"):
        raise SystemExit(f"ENV008 Missing weights field in {artifact}. Provide matching metadata.")
    weights = artifact.parent / model["weights"]
    if not weights.is_file():
        raise SystemExit(f"ENV005 Missing portion weights: {weights}. Restore the file referenced by {artifact}.")
    from food_calorie_estimation.config import BackboneSettings
    from food_calorie_estimation.portion_model import PortionModel

    try:
        backbone = BackboneSettings.model_validate(model.get("backbone"))
        if not PortionModel.load(artifact).modes:
            raise ValueError("no prediction modes")
    except (ValueError, KeyError, TypeError, OSError, EOFError, BadZipFile, IndexError) as error:
        raise SystemExit(f"ENV008 Invalid portion model {artifact}: {error}") from error
    detector_weights = detector.with_suffix(".npz")
    if detector.is_file() or detector_weights.is_file():
        detector_config = metadata(detector)
        spec = detector_config.get("backbone")
        if not detector_weights.is_file():
            raise SystemExit(f"ENV005 Missing detector weights: {detector_weights}. Restore the matching NPZ.")
        if not isinstance(spec, dict) or (spec.get("name"), spec.get("revision")) != (backbone.name, backbone.revision):
            raise SystemExit(f"ENV008 Use a detector trained with the same backbone as {artifact}.")
        check_detector_weights(detector_weights, detector_config)
    else:
        print(f"Warning: {detector} is absent. Unannotated photos will use whole-frame prediction.", file=sys.stderr)
    check_cache(backbone.name, backbone.revision)


def check_config(training: str | None = None) -> None:
    from yaml import YAMLError

    from food_calorie_estimation.config import DataConfig, ExperimentConfig, ModelConfig, load_yaml_config
    from food_calorie_estimation.data.ingest import load_energy_density

    try:
        data = load_yaml_config("configs/data.yaml", DataConfig)
        model = load_yaml_config("configs/model.yaml", ModelConfig)
        load_yaml_config("configs/experiment.yaml", ExperimentConfig)
        load_energy_density(data.energy_density_path)
        if training:
            if model.portion_model is None or (training == "detector" and model.detector is None):
                raise ValueError(f"missing model settings for {training} training")
            required = [data.processed_path]
            if data.fpb:
                required.append(data.fpb.processed_path)
            if training == "portion":
                if data.food101:
                    required.append(data.food101.processed_path)
                required.append(model.portion_model.features_path)
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise SystemExit(f"ENV010 Prepare the missing {training} training inputs: {', '.join(missing)}")
    except (OSError, ValueError, YAMLError) as error:
        raise SystemExit(f"ENV006 Check the repository configuration: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local prerequisites without downloading models.")
    parser.add_argument("--mode", choices=["setup", "check", "demo", "inference", "training"], required=True)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/models/portion-model.json"))
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", choices=["portion", "detector"])
    args = parser.parse_args()
    if not shutil.which("poetry"):
        raise SystemExit("ENV002 Install Poetry 2 and add it to PATH.")
    if not (3, 12) <= sys.version_info[:2] < (4, 0):
        raise SystemExit("ENV001 Use Python >=3.12,<4.0.")
    if args.mode == "setup":
        return
    required = ["food_calorie_estimation", "torch", "transformers", "huggingface_hub"]
    if args.mode == "check":
        required.extend(["pytest", "mypy", "black", "ruff"])
    if args.mode in ("check", "demo"):
        required.append("gradio")
    missing = [name for name in required if find_spec(name) is None]
    if missing:
        raise SystemExit(f"ENV003 Missing {', '.join(missing)}. Run make setup.")
    if args.mode == "training":
        if not args.model:
            parser.error("--mode training requires --model portion or detector")
        check_config(args.model)
    elif args.mode == "check":
        check_config()
    else:
        if args.mode == "demo":
            check_port(args.port)
        elif not args.image or not args.image.is_file():
            raise SystemExit("ENV010 Provide an existing image with IMAGE=path/to/photo.jpg.")
        check_artifacts(args.artifact, Path("artifacts/models/food-detector.json"))
    print(f"Local {args.mode} prerequisites checked.", file=sys.stderr)


if __name__ == "__main__":
    main()
