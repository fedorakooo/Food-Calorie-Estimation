from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from food_calorie_estimation.data.ingest import read_annotation_objects
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.vision.detector import FoodDetector
from food_calorie_estimation.vision.embeddings import BackboneSpec, FrozenBackbone, load_rgb

_ARTIFACT = Path("artifacts/models/portion-model.json")
_DETECTOR = Path("artifacts/models/food-detector.json")
_ECUSTFD = Path("data/raw/ecustfd")
_MODE_TEXT = {"scaled": "food box + coin (most precise)", "box": "food box", "image": "whole frame"}
_BOX_SOURCE = {
    "annotation": "dataset annotation",
    "caller": "user boxes",
    "detector": "food detector",
    "whole_frame": "whole frame",
}
_WARNINGS = {
    "research_only": "Research use only, not for dietary decisions.",
    "no_scale_reference": "No scale reference: mass is estimated from appearance only.",
    "no_food_localization": "Whole frame used: no food box was provided.",
    "no_food_detected": "The detector found no food: the whole frame is treated as one item.",
    "approximate_energy_density": "Calories per 100 g are a proxy from a similar USDA food (wider interval).",
    "low_classifier_confidence": "The classifier is not confident about the food class.",
    "top_class_has_no_energy_density": "No energy density for the recognised food: calories are not reported.",
    "unsupported_class_probability_discarded": "Part of the class probability had no energy density and was ignored.",
}


class _Predictor:
    """Loads the frozen backbone once and serves repeated predictions."""

    def __init__(self, artifact: Path) -> None:
        backbone = PortionModel.load(artifact).metadata["backbone"]
        spec = BackboneSpec(
            str(backbone["name"]),
            str(backbone["revision"]),
            int(backbone["input_size"]),
            float(backbone["crop_margin"]),
        )
        self.artifact = artifact
        self.backbone = FrozenBackbone(spec)
        self.detector = FoodDetector.load(_DETECTOR, self.backbone) if _DETECTOR.is_file() else None

    def __call__(self, paths: list[Path], annotations: list[Path] | None, interval: float, sims: int) -> dict[str, Any]:
        result: dict[str, Any] = predict_portion(
            paths,
            self.artifact,
            n_simulations=sims,
            interval_level=interval,
            seed=42,
            annotation_paths=annotations,
            backbone=self.backbone,
            detector=self.detector if len(paths) == 1 else None,
        )
        return result


def _annotation_for(path: Path) -> Path | None:
    candidate = _ECUSTFD / "Annotations" / f"{path.stem}.xml"
    return candidate if candidate.is_file() else None


def _example_images(limit: int = 12) -> list[str]:
    split = _ECUSTFD / "ImageSets" / "Main" / "test.txt"
    if not split.is_file():
        return []
    stems = split.read_text().split()
    random.Random(0).shuffle(stems)
    found = [_ECUSTFD / "JPEGImages" / f"{stem}.JPG" for stem in stems]
    return [str(path) for path in found if path.is_file()][:limit]


def _draw(path: Path, annotation: Path | None, items: list[dict[str, Any]] | None = None) -> Image.Image:
    image = load_rgb(path)
    width = max(3, round(max(image.size) / 200))
    for index, item in enumerate(items or [], start=1):
        if item.get("box") and annotation is None:
            ImageDraw.Draw(image).rectangle(item["box"], outline="lime", width=width)
            ImageDraw.Draw(image).text((item["box"][0] + width, item["box"][1] + width), str(index), fill="yellow")
    if annotation is not None:
        draw = ImageDraw.Draw(image)
        foods, coins = read_annotation_objects(annotation)
        for _, box in foods:
            if box is not None:
                draw.rectangle(box, outline="lime", width=6)
        for coin in coins:
            draw.rectangle(coin, outline="orange", width=6)
    return image


def _range(value: dict[str, Any]) -> str:
    low, high = value["interval"]
    return f"{value['median']:.0f} ({low:.0f}-{high:.0f})"


def _format(result: dict[str, Any]) -> tuple[str, list[list[Any]]]:
    level = round(float(result["interval_level"]) * 100)
    source = _BOX_SOURCE.get(result.get("food_boxes_from"), "unknown")
    lines = [f"### Input mode: {_MODE_TEXT[result['mode']]} | views: {result['views']} | boxes: {source}"]
    total = result["total_calories_kcal"]
    if total:
        low, high = total["interval"]
        lines.append(f"## Total: **{total['median']:.0f} kcal** ({level}% interval: {low:.0f}-{high:.0f})")
        lines.append(f"Items: {result['n_items']} | total mass: {result['total_mass_g']['estimate']:.0f} g")
        if total["items_without_calories"]:
            lines.append(f"{total['items_without_calories']} item(s) have no calories and are not in the total.")
    else:
        lines.append("## Total calories: not available")
    rows: list[list[Any]] = []
    notes: set[str] = set()
    for index, item in enumerate(result["items"], start=1):
        top = item["top_classes"]
        mass = item["mass_g"]
        mass_text = f"{mass['estimate']:.0f} ({mass['interval'][0]:.0f}-{mass['interval'][1]:.0f})"
        calories = item["calories_kcal"]
        rows.append(
            [
                index,
                top[0]["class"],
                ", ".join(f"{c['class']} {c['probability']:.0%}" for c in top),
                mass_text,
                "n/a" if calories is None else _range(calories),
            ]
        )
        notes.update(item["warnings"])
    lines.extend(f"- {_WARNINGS.get(code, code)}" for code in sorted(notes))
    detector = result.get("detector_version")
    lines.append(f"\nModel: `{result['model_version']}`" + (f" | detector: `{detector}`" if detector else ""))
    return "\n".join(lines), rows


def build_app(artifact: Path = _ARTIFACT) -> Any:
    import gradio as gr

    predictor = _Predictor(artifact)

    def run(files: list[str] | None, use_annotation: bool, interval: float, sims: float) -> tuple[Any, ...]:
        if not files:
            raise gr.Error("Select at least one image.")
        paths = [Path(f) for f in files]
        annotations: list[Path] | None = None
        if use_annotation:
            found = [_annotation_for(path) for path in paths]
            if all(found):
                annotations = [a for a in found if a is not None]
            else:
                gr.Warning("No dataset annotation for some images: foods are detected automatically.")
        try:
            result = predictor(paths, annotations, interval / 100, int(sims))
        except ValueError as error:
            raise gr.Error(str(error)) from error
        summary, rows = _format(result)
        shown = result["items"] if len(paths) == 1 else None
        preview = [
            (_draw(path, annotations[i] if annotations else None, shown), path.name) for i, path in enumerate(paths)
        ]
        return summary, rows, preview, result

    with gr.Blocks(title="Food Calorie Estimation") as demo:
        gr.Markdown(
            "# Food Calorie Estimation\nUpload one food photo: every food on it is detected, recognised and weighed, "
            "with calories per item and in total. **Several photos are treated as views of ONE food item.** "
            "Research demo only."
        )
        with gr.Row():
            with gr.Column():
                files = gr.File(label="Images", file_count="multiple", file_types=["image"], type="filepath")
                examples = _example_images()
                if examples:
                    gr.Examples([[[e]] for e in examples], inputs=[files], label="ECUSTFD test examples (click)")
                use_annotation = gr.Checkbox(
                    True, label="Use dataset food boxes + coin when available (otherwise the detector finds them)"
                )
                interval = gr.Slider(50, 99, 90, step=1, label="Interval level, %")
                sims = gr.Slider(1000, 20000, 5000, step=1000, label="Monte Carlo simulations")
                button = gr.Button("Estimate", variant="primary")
            with gr.Column():
                summary = gr.Markdown()
                table = gr.Dataframe(
                    headers=["#", "Food", "Top classes", "Mass, g (interval)", "Calories, kcal (interval)"],
                    interactive=False,
                )
                gallery = gr.Gallery(label="Input (green: food, orange: coin)", columns=3, height=260)
                raw = gr.JSON(label="Raw output", open=False)
        button.click(run, [files, use_annotation, interval, sims], [summary, table, gallery, raw])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the food calorie estimation demo UI")
    parser.add_argument("--artifact", type=Path, default=_ARTIFACT)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public gradio link")
    args = parser.parse_args()
    build_app(args.artifact).launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
