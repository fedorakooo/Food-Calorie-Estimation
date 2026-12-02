from __future__ import annotations

import argparse
import hashlib
import html
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from food_calorie_estimation.data.ingest import read_annotation_objects
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.vision.detector import FoodDetector
from food_calorie_estimation.vision.embeddings import BackboneSpec, FrozenBackbone, load_rgb

_ARTIFACT = Path("artifacts/models/portion-model.json")
_DETECTOR = Path("artifacts/models/food-detector.json")
_ECUSTFD = Path("data/raw/ecustfd")
# Prepared observation tables: dataset labels for known photos and the example cases.
_OBSERVATIONS = (
    Path("data/processed/observations.parquet"),
    Path("data/processed/fpb-observations.parquet"),
    Path("data/processed/food101-observations.parquet"),
)
_SOURCE_TEXT = {"ecustfd": "ECUSTFD", "fpb": "FPB", "food101": "Food-101"}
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
    "class_never_weighed": (
        "Photo-only class: no portion of this dish was ever weighed, so its mass comes from the photo alone "
        "(about 72 g MAE on FPB-like photos; close-ups that fill the frame come out too heavy)."
    ),
}
_PHOTO_ONLY = "class_never_weighed"


@dataclass(frozen=True)
class _Truth:
    """Dataset label of a known photo: the foods on it and, when weighed, their total mass and calories."""

    source: str
    split: str | None
    classes: tuple[str, ...]
    mass_g: float | None
    calories_kcal: float | None


@dataclass(frozen=True)
class _Case:
    path: str
    label: str


def _load_observations(paths: tuple[Path, ...] = _OBSERVATIONS) -> pd.DataFrame:
    """One row per labelled food object; `split` is the recognition split where a source has one."""

    columns = ["image_path", "image_sha256", "source_dataset", "food_class", "split", "portion_mass_g", "calories_kcal"]
    frames = []
    for path in paths:
        if not path.is_file():
            continue
        frame = pd.read_parquet(path)
        if "recognition_split" in frame:
            frame["split"] = frame["recognition_split"].fillna(frame["split"])
        frames.append(frame[columns])
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def _truth_index(observations: pd.DataFrame) -> dict[str, _Truth]:
    """Dataset label per image content hash (uploads are renamed and copied, the bytes stay the same)."""

    index: dict[str, _Truth] = {}
    for digest, rows in observations.groupby("image_sha256", sort=False):
        mass = rows["portion_mass_g"]
        calories = rows["calories_kcal"]
        split = rows["split"].dropna()
        index[str(digest)] = _Truth(
            source=str(rows["source_dataset"].iat[0]),
            split=str(split.iat[0]) if len(split) else None,
            classes=tuple(sorted(set(rows["food_class"]))),
            mass_g=float(mass.sum()) if mass.notna().all() else None,
            calories_kcal=float(calories.sum()) if calories.notna().all() else None,
        )
    return index


def _pick_cases(
    observations: pd.DataFrame,
    source: str,
    limit: int,
    *,
    classes: set[str] | None = None,
    multi_item: int = 0,
    seed: int = 0,
) -> list[_Case]:
    """Test-split photos of one source, one per label, with up to `multi_item` photos of several foods first."""

    rows = observations[(observations["source_dataset"] == source) & (observations["split"] == "test")]
    if classes is not None:
        rows = rows[rows["food_class"].isin(classes)]
    if rows.empty:
        return []
    grouped = rows.groupby("image_path", sort=True)["food_class"].agg(lambda s: " + ".join(sorted(set(s))))
    images = [(str(image), str(label)) for image, label in grouped.items()]
    order = [int(i) for i in np.random.default_rng(seed).permutation(len(images))]
    several = [i for i in order if " + " in images[i][1]][:multi_item]
    cases: list[_Case] = []
    seen: set[str] = set()
    for position in several + order:
        image, label = images[position]
        if label in seen or not Path(image).is_file():
            continue
        seen.add(label)
        cases.append(_Case(image, label))
        if len(cases) == limit:
            break
    return cases


def _vocabulary_text(labels: list[str], photo_only: set[str], observations: pd.DataFrame) -> str:
    """Markdown list of the classes the model can name, grouped by how their mass is known."""

    weighed = observations[observations["portion_mass_g"].notna()]
    groups = [
        (title, sorted(set(weighed.loc[weighed["source_dataset"] == source, "food_class"])))
        for source, title in (("ecustfd", "Weighed next to a coin (ECUSTFD)"), ("fpb", "Weighed plates (FPB)"))
    ]
    groups.append(("Photo-only: named from Food-101 photos, never weighed", sorted(photo_only)))
    lines = [f"The model names **{len(labels)} classes**; a class can be weighed in both sources."]
    lines.extend(f"\n**{title}: {len(names)}**\n\n{', '.join(names)}" for title, names in groups if names)
    return "\n".join(lines)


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


def _mass_text(mass: dict[str, Any]) -> str:
    interval = mass.get("interval")
    if interval is None:
        return f"{mass['estimate']:.0f}"
    return f"{mass['estimate']:.0f} ({interval[0]:.0f}-{interval[1]:.0f})"


def _top_classes_text(top: list[dict[str, Any]]) -> str:
    return ", ".join(
        f"{c['class']} {c['probability']:.0%}" + ("" if c.get("has_energy_density", True) else " (no kcal data)")
        for c in top
    )


def _uncertainty_text(breakdown: dict[str, float] | None) -> str:
    if not breakdown:
        return "-"
    return ", ".join(f"{name} {share:.0%}" for name, share in breakdown.items())


def _signed(value: float, reference: float, unit: str) -> str:
    share = f" ({(value - reference) / reference:+.0%})" if reference > 0 else ""
    return f"{value - reference:+.0f} {unit}{share}"


def _truth_text(result: dict[str, Any], truth: _Truth) -> list[str]:
    """Compare the estimate with the dataset label of a known photo."""

    lines = [f"### Dataset label ({_SOURCE_TEXT.get(truth.source, truth.source)}, split: {truth.split or 'none'})"]
    if truth.split in {"train", "validation"}:
        lines.append("- This photo was used for fitting: the estimate is optimistic.")
    named = {item["food_class"] for item in result["items"]}
    found = sum(food in named for food in truth.classes)
    lines.append(f"- Labelled: **{' + '.join(truth.classes)}** | named by the model: {found} of {len(truth.classes)}")
    if truth.mass_g is None:
        lines.append("- No weighed portion exists for this photo: only the food class can be checked.")
        return lines
    weighed = f"Weighed: {truth.mass_g:.0f} g"
    errors = [f"mass {_signed(float(result['total_mass_g']['estimate']), truth.mass_g, 'g')}"]
    if truth.calories_kcal is not None:
        weighed += f", {truth.calories_kcal:.0f} kcal"
        total = result["total_calories_kcal"]
        if total:
            errors.append(f"calories {_signed(float(total['median']), truth.calories_kcal, 'kcal')}")
    lines.append(f"- {weighed} | estimate minus label: {', '.join(errors)}")
    return lines


def _format(result: dict[str, Any], truth: _Truth | None = None) -> tuple[str, list[list[Any]]]:
    level = round(float(result["interval_level"]) * 100)
    source = _BOX_SOURCE.get(str(result.get("food_boxes_from")), "unknown")
    lines = [f"### Input mode: {_MODE_TEXT[result['mode']]} | views: {result['views']} | boxes: {source}"]
    total = result["total_calories_kcal"]
    total_mass = result["total_mass_g"]
    if total:
        low, high = total["interval"]
        lines.append(f"## Total: **{total['median']:.0f} kcal** ({level}% interval: {low:.0f}-{high:.0f})")
        lines.append(
            f"Items: {result['n_items']} | total mass: {_mass_text(total_mass)} g | mean: {total['mean']:.0f} kcal"
        )
        if total["items_without_calories"]:
            lines.append(
                f"{total['items_without_calories']} item(s) have no calories and are not in the total "
                "(the mass interval is then not available)."
            )
    else:
        lines.append("## Total calories: not available")
        lines.append(f"Items: {result['n_items']} | total mass: {_mass_text(total_mass)} g")
    rows: list[list[Any]] = []
    notes: set[str] = set()
    for index, item in enumerate(result["items"], start=1):
        calories = item["calories_kcal"]
        score = item.get("detection_score")
        density = item.get("energy_density_kcal_per_100g")
        rows.append(
            [
                index,
                item["food_class"] + (" (photo-only)" if _PHOTO_ONLY in item["warnings"] else ""),
                _top_classes_text(item["top_classes"]),
                "-" if score is None else f"{score:.0%}",
                _mass_text(item["mass_g"]),
                "n/a" if density is None else f"{density:.0f}",
                "n/a" if calories is None else _range(calories),
                _uncertainty_text(item.get("uncertainty_breakdown")),
            ]
        )
        notes.update(item["warnings"])
    lines.extend(f"- {_WARNINGS.get(code, code)}" for code in sorted(notes))
    if truth is not None:
        lines.extend(_truth_text(result, truth))
    detector = result.get("detector_version")
    versions = [f"Model: `{result['model_version']}`"]
    if detector:
        versions.append(f"detector: `{detector}`")
    if result.get("energy_density_version"):
        versions.append(f"energy density: `{result['energy_density_version']}`")
    lines.append("\n" + " | ".join(versions))
    return "\n".join(lines), rows


_TIPS = {
    "no_scale_reference": "No coin or other size reference in the photo, so the portion size is judged by eye.",
    "no_food_localization": "No food area was marked, so the whole picture was used.",
    "no_food_detected": "No food was found on the photo, so the whole picture was treated as one dish.",
    "approximate_energy_density": "Calories per 100 g come from a similar food, so the range is wider.",
    "low_classifier_confidence": "The food name is uncertain: check it in the table below.",
    "top_class_has_no_energy_density": "The food was recognised, but there is no calorie data for it.",
    _PHOTO_ONLY: "This dish was never weighed in the training data: its weight is a rough guess from the photo.",
}
_EMPTY_CARD = (
    '<div class="fce-card fce-empty"><div class="fce-label">Your result will appear here</div>'
    '<div class="fce-sub">Upload a photo or pick a sample on the left, then press <b>Estimate calories</b>.'
    "</div></div>"
)
_TABLE_HEADERS = ["#", "Food", "Weight, g", "Calories, kcal", "Likely range, kcal", "Confidence"]
_DETAIL_HEADERS = [
    "#",
    "Food",
    "Top classes",
    "Detection",
    "Mass, g (interval)",
    "kcal / 100 g",
    "Calories, kcal (interval)",
    "Uncertainty share",
]
_CSS = """
.fce-card {border-radius: 16px; padding: 24px; background: var(--color-accent-soft);
  border: 1px solid var(--border-color-accent);}
.fce-empty {background: var(--block-background-fill); border-style: dashed; border-color: var(--border-color-primary);}
.fce-label {font-size: 0.95rem; opacity: 0.75; text-transform: uppercase; letter-spacing: 0.04em;}
.fce-total {font-size: 3.2rem; font-weight: 700; line-height: 1.1; margin: 6px 0;}
.fce-total span {font-size: 1.3rem; font-weight: 500; opacity: 0.7;}
.fce-sub {font-size: 1.05rem;}
.fce-meta {margin-top: 10px; opacity: 0.85;}
.fce-truth {margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border-color-primary); font-size: 0.95rem;}
.fce-footer {opacity: 0.7; font-size: 0.85rem; text-align: center;}
"""


def _food_name(food_class: str) -> str:
    name = food_class.replace("_", " ").strip()
    return name[:1].upper() + name[1:]


def _confidence(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    return "Medium" if probability >= 0.4 else "Low"


def _headline(result: dict[str, Any], truth: _Truth | None = None) -> str:
    """HTML result card: total calories, the likely range and the food weight in plain words."""

    total = result["total_calories_kcal"]
    level = round(float(result["interval_level"]) * 100)
    count = int(result["n_items"])
    items = f"{count} food item" + ("" if count == 1 else "s")
    foods = ", ".join(html.escape(_food_name(item["food_class"])) for item in result["items"])
    parts = ['<div class="fce-card">', '<div class="fce-label">Estimated calories</div>']
    if total:
        low, high = total["interval"]
        parts.append(f'<div class="fce-total">{total["median"]:.0f} <span>kcal</span></div>')
        parts.append(f'<div class="fce-sub">{level}% likely between {low:.0f} and {high:.0f} kcal</div>')
    else:
        parts.append('<div class="fce-total">&mdash;</div>')
        parts.append('<div class="fce-sub">Calories are not available for this food.</div>')
    meta = f"About {result['total_mass_g']['estimate']:.0f} g &middot; {items}" + (f": {foods}" if foods else "")
    parts.append(f'<div class="fce-meta">{meta}</div>')
    if truth is not None and truth.calories_kcal is not None:
        weighed = f"{truth.calories_kcal:.0f} kcal" + ("" if truth.mass_g is None else f", {truth.mass_g:.0f} g")
        parts.append(f'<div class="fce-truth">Known answer for this sample photo: {weighed}</div>')
    parts.append("</div>")
    return "".join(parts)


def _tips(result: dict[str, Any]) -> str:
    """Plain-language notes about what limits this estimate; empty when there is nothing to say."""

    codes = {code for item in result["items"] for code in item["warnings"]}
    tips = [tip for code, tip in _TIPS.items() if code in codes]
    if not tips:
        return ""
    return "**Good to know**\n" + "\n".join(f"- {tip}" for tip in tips)


def _simple_rows(result: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for index, item in enumerate(result["items"], start=1):
        calories = item["calories_kcal"]
        top = item["top_classes"]
        rows.append(
            [
                index,
                _food_name(item["food_class"]),
                f"{item['mass_g']['estimate']:.0f}",
                "n/a" if calories is None else f"{calories['median']:.0f}",
                "n/a" if calories is None else f"{calories['interval'][0]:.0f}-{calories['interval'][1]:.0f}",
                _confidence(float(top[0]["probability"])) if top else "-",
            ]
        )
    return rows


def build_app(artifact: Path = _ARTIFACT) -> Any:
    import gradio as gr

    predictor = _Predictor(artifact)
    metadata = PortionModel.load(artifact).metadata
    photo_only = set(metadata.get("unweighed_mass_classes", []))
    observations = _load_observations()
    truths = _truth_index(observations)
    case_groups = [
        (
            "With a coin",
            "A single food next to a coin, which gives the true size: the most accurate case.",
            _pick_cases(observations, "ecustfd", 12),
        ),
        (
            "Plates and trays",
            "Plates with up to three foods: each one is found, named and weighed from the photo.",
            _pick_cases(observations, "fpb", 12, multi_item=4),
        ),
        (
            "Restaurant dishes",
            "Dishes the model can name but never saw weighed, so the weight is a rough guess from the photo.",
            _pick_cases(observations, "food101", 16, classes=photo_only),
        ),
    ]
    outputs_count = 7

    def run(files: list[str] | None, use_annotation: bool, interval: float, sims: float) -> tuple[Any, ...]:
        if not files:
            raise gr.Error("Please upload a food photo first, or pick a sample photo.")
        paths = [Path(f) for f in files]
        annotations: list[Path] | None = None
        if use_annotation:
            found = [_annotation_for(path) for path in paths]
            if all(found):
                annotations = [a for a in found if a is not None]
        try:
            result = predictor(paths, annotations, interval / 100, int(sims))
        except ValueError as error:
            raise gr.Error(str(error)) from error
        truth = truths.get(hashlib.sha256(paths[0].read_bytes()).hexdigest()) if len(paths) == 1 else None
        details, detail_rows = _format(result, truth)
        shown = result["items"] if len(paths) == 1 else None
        preview = [
            (_draw(path, annotations[i] if annotations else None, shown), path.name) for i, path in enumerate(paths)
        ]
        return _headline(result, truth), _tips(result), _simple_rows(result), preview, details, detail_rows, result

    def clear() -> tuple[Any, ...]:
        return (None, _EMPTY_CARD) + (None,) * (outputs_count - 1)

    with gr.Blocks(title="Food Calorie Estimation") as demo:
        gr.Markdown(
            "# 🍽️ How many calories are on my plate?\n"
            "Take a photo of your meal from above, at about arm's length, so the whole plate is visible. "
            "We find each food on it, estimate its weight and calories, and show how sure we are."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                files = gr.File(
                    label="1. Your food photo",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                    height=180,
                )
                with gr.Row():
                    clear_button = gr.Button("Clear", variant="secondary", scale=1)
                    button = gr.Button("2. Estimate calories", variant="primary", size="lg", scale=3)
                with gr.Accordion("No photo at hand? Try a sample", open=True):
                    with gr.Tabs():
                        for title, description, cases in case_groups:
                            if not cases:
                                continue
                            with gr.Tab(title):
                                gr.Markdown(description)
                                gr.Examples(
                                    [[[case.path]] for case in cases],
                                    inputs=[files],
                                    example_labels=[_food_name(case.label) for case in cases],
                                    label="Click a sample, then press Estimate calories",
                                )
                with gr.Accordion("⚙️ Advanced settings", open=False):
                    gr.Markdown(
                        "Several uploaded photos are treated as different views of **one** food item, "
                        "not as separate meals."
                    )
                    use_annotation = gr.Checkbox(
                        True,
                        label="Use dataset food boxes and coin when available",
                        info="Only sample photos have them; otherwise the food detector finds the food.",
                    )
                    interval = gr.Slider(
                        50, 99, 90, step=1, label="Range confidence, %", info="How sure the likely range should be."
                    )
                    sims = gr.Slider(
                        1000,
                        20000,
                        5000,
                        step=1000,
                        label="Monte Carlo simulations",
                        info="More simulations give a steadier range but take longer.",
                    )
            with gr.Column(scale=6):
                headline = gr.HTML(_EMPTY_CARD)
                tips = gr.Markdown()
                table = gr.Dataframe(
                    headers=_TABLE_HEADERS,
                    label="Foods on the photo (numbers match the boxes)",
                    interactive=False,
                    wrap=True,
                )
                gallery = gr.Gallery(label="What we found", columns=3, height=320, object_fit="contain")
                with gr.Accordion("🔬 Advanced details", open=False):
                    gr.Markdown("Green boxes mark food, orange boxes mark the coin used for scale.")
                    details = gr.Markdown()
                    detail_table = gr.Dataframe(headers=_DETAIL_HEADERS, interactive=False, wrap=True)
                    raw = gr.JSON(label="Raw output", open=False)
                    with gr.Accordion("Food classes the model knows", open=False):
                        gr.Markdown(_vocabulary_text(list(metadata["labels"]), photo_only, observations))
        gr.Markdown(
            "Research demo: estimates can be far off and are not suitable for dietary or medical decisions.",
            elem_classes="fce-footer",
        )
        outputs = [headline, tips, table, gallery, details, detail_table, raw]
        button.click(run, [files, use_annotation, interval, sims], outputs)
        clear_button.click(clear, None, [files, *outputs])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the food calorie estimation demo UI")
    parser.add_argument("--artifact", type=Path, default=_ARTIFACT)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public gradio link")
    args = parser.parse_args()
    import gradio as gr

    build_app(args.artifact).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(primary_hue="emerald"),
        css=_CSS,
    )


if __name__ == "__main__":
    main()
