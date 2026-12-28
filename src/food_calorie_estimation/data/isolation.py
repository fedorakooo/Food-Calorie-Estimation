import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def _check_masks(keys: np.ndarray, candidate: np.ndarray, protected: np.ndarray) -> None:
    if keys.ndim != 1 or any(mask.shape != keys.shape or mask.dtype != bool for mask in (candidate, protected)):
        raise ValueError("MLS001: expected aligned one-dimensional keys and boolean masks")
    if (candidate & protected).any():
        raise ValueError("MLS004: the same row cannot be both fitted and held out")


def isolated_fit_mask(image_hashes: np.ndarray, candidate_fit: np.ndarray, protected: np.ndarray) -> np.ndarray:
    _check_masks(image_hashes, candidate_fit, protected)
    return candidate_fit & ~pd.Index(image_hashes).isin(image_hashes[protected])


def validate_isolation(groups: np.ndarray, image_hashes: np.ndarray, fitted: np.ndarray, held_out: np.ndarray) -> None:
    _check_masks(groups, fitted, held_out)
    _check_masks(image_hashes, fitted, held_out)
    if set(groups[fitted]) & set(groups[held_out]):
        raise ValueError("MLS002: training and control groups overlap; check group assignments")
    if set(image_hashes[fitted]) & set(image_hashes[held_out]):
        raise ValueError("MLS003: training and control images overlap; exclude protected hashes")


@dataclass(frozen=True)
class SplitPlan:
    rows: pd.DataFrame
    weighed: int
    fit: np.ndarray
    protected: np.ndarray

    @property
    def fitted(self) -> np.ndarray:
        return self.fit[: self.weighed]

    @property
    def recognition_fit(self) -> np.ndarray | None:
        return self.fit[self.weighed :] if self.weighed < len(self.fit) else None

    def fold(
        self, assignments: np.ndarray, index: int, all_data: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if assignments.shape != (self.weighed,):
            raise ValueError("MLS006: expected one assignment per weighed observation")
        held = assignments == index
        if not held.any() or (not all_data and (held & ~self.fitted).any()):
            raise ValueError(f"MLS006: empty or out-of-pool validation fold {index}")
        candidates = self.fit.copy()
        candidates[: self.weighed] = (assignments >= 0) & ~held
        if not all_data:
            candidates &= self.fit
        protected = np.zeros_like(candidates)
        protected[: self.weighed] = held
        hashes = self.rows.image_sha256.to_numpy()
        groups = self.rows.group_id.to_numpy()
        safe = isolated_fit_mask(hashes, candidates, protected)
        validate_isolation(groups, hashes, safe, protected)
        if not safe[: self.weighed].any():
            raise ValueError(f"MLS005: no weighed training data left in fold {index}")
        return safe[: self.weighed], held, safe[self.weighed :] if self.recognition_fit is not None else None

    def fingerprint(self) -> str:
        records = sorted(
            self.rows.assign(weighed=self.rows.index < self.weighed, fitted=self.fit.tolist()).itertuples(
                index=False, name=None
            )
        )
        return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()

    def audit(self) -> dict[str, object]:
        rows = self.rows
        candidate = ~self.protected
        excluded = candidate & ~self.fit
        hashes = rows.image_sha256
        protected = set(hashes[self.protected])
        return {
            "rows": len(rows),
            "split_rows": rows.split.value_counts().to_dict(),
            "groups": int(rows.group_id.nunique()),
            "images": int(hashes.nunique()),
            "mixed_images": int((rows.groupby("image_sha256").split.nunique() > 1).sum()),
            "recognition_conflicts": int((rows.iloc[self.weighed :].groupby("image_sha256").split.nunique() > 1).sum()),
            "raw_shared_images": len(set(hashes[candidate]) & protected),
            "shared_fit_test_images": len(set(hashes[self.fit]) & protected),
            "shared_fit_test_groups": len(set(rows.group_id[self.fit]) & set(rows.group_id[self.protected])),
            "excluded_fit_rows": int(excluded[: self.weighed].sum()),
            "excluded_recognition_rows": int(excluded[self.weighed :].sum()),
            "weighed_fit_rows": int(self.fitted.sum()),
            "lost_weighed_groups": len(
                set(rows.group_id.iloc[: self.weighed][candidate[: self.weighed]])
                - set(rows.group_id.iloc[: self.weighed][self.fitted])
            ),
            "lost_weighed_classes": sorted(
                set(rows.food_class.iloc[: self.weighed][candidate[: self.weighed]])
                - set(rows.food_class.iloc[: self.weighed][self.fitted])
            ),
            "sources": {
                str(name): {
                    "rows": len(part),
                    "fit_rows": int(self.fit[part.index].sum()),
                    "images": int(part.image_sha256.nunique()),
                    "groups": int(part.group_id.nunique()),
                    "split_rows": part.split.value_counts().to_dict(),
                }
                for name, part in rows.groupby("source_dataset")
            },
        }


def split_plan(observations: pd.DataFrame, recognition: pd.DataFrame | None, fit_splits: Sequence[str]) -> SplitPlan:
    columns = ["sample_id", "source_dataset", "group_id", "image_sha256", "food_class"]
    if not set(columns + ["split"]).issubset(observations) or (
        recognition is not None and len(recognition) and not set(columns + ["recognition_split"]).issubset(recognition)
    ):
        raise ValueError("MLS001: missing split columns; run prepare-data")
    parts = [observations[columns + ["split"]]]
    if recognition is not None and len(recognition):
        parts.append(recognition[columns + ["recognition_split"]].rename(columns={"recognition_split": "split"}))
    rows = pd.concat(parts, ignore_index=True)
    if (
        rows.isna().any().any()
        or rows.sample_id.duplicated().any()
        or not rows.image_sha256.astype("string").str.fullmatch("[0-9a-f]{64}").all()
    ):
        raise ValueError("MLS001: missing split identity, invalid SHA-256 or duplicate sample; run prepare-data")
    if not rows.split.isin(["train", "validation", "test"]).all() or not set(fit_splits) <= {"train", "validation"}:
        raise ValueError("MLS004: invalid split assignments or fitted splits")
    candidate = rows.split.isin(fit_splits).to_numpy(dtype=bool)
    protected = ~candidate
    hashes = rows.image_sha256.to_numpy()
    safe = isolated_fit_mask(hashes, candidate, protected)
    validate_isolation(rows.group_id.to_numpy(), hashes, safe, protected)
    if not safe[: len(observations)].any() or not observations.split.eq("test").any():
        raise ValueError("MLS005: need nonempty weighed fit and test sets after exclusion")
    return SplitPlan(rows, len(observations), safe, protected)


def protocol_status(metadata: Mapping[str, Any], fingerprint: str) -> str:
    if not any(key in metadata for key in ("split_protocol_version", "split_protocol", "split_fingerprint")):
        return "legacy_unverified"
    if (
        type(metadata.get("split_protocol_version")) is not int
        or metadata.get("split_protocol_version") != 1
        or metadata.get("split_protocol") != "grouped_with_image_exclusion"
        or metadata.get("split_fingerprint") != fingerprint
    ):
        raise ValueError("MLS007: split protocol or fingerprint mismatch; use the original training data and splits")
    return "verified"
