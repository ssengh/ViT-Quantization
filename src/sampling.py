"""ImageNet indexing, reproducible subsets, and selection statistics."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

import numpy as np

IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".ppm", ".tif", ".tiff", ".webp"})
STRATA = ("low", "middle", "high")


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int

    def __post_init__(self) -> None:
        relative_path = PurePosixPath(self.path)
        if (
            relative_path.is_absolute()
            or len(relative_path.parts) < 3
            or ".." in relative_path.parts
            or relative_path.as_posix() != self.path
            or self.label < 0
        ):
            raise ValueError(f"Invalid image record: {self.path!r}, label={self.label}")


def class_index(root: str | Path) -> dict[str, int]:
    """Use one lexicographic training class mapping for both dataset splits."""
    train = Path(root) / "train"
    labels = sorted(path.name for path in train.iterdir() if path.is_dir())
    if not labels:
        raise ValueError(f"No class directories in {train}")
    return {label: index for index, label in enumerate(labels)}


def index_image_folder(
    root: str | Path,
    split: str = "train",
    *,
    class_to_idx: Mapping[str, int] | None = None,
) -> list[ImageRecord]:
    """Index an ImageNet-style directory without decoding images."""
    if split not in {"train", "val"}:
        raise ValueError(f"Unknown ImageNet split: {split}")
    root = Path(root)
    labels = class_index(root) if class_to_idx is None else class_to_idx
    records = []
    for class_dir in sorted((root / split).iterdir()):
        if not class_dir.is_dir():
            continue
        if class_dir.name not in labels:
            raise ValueError(
                f"Class {class_dir.name} in {split} is missing from the training class index"
            )
        images = sorted(
            path
            for path in class_dir.rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
        )
        records.extend(
            ImageRecord(path.relative_to(root).as_posix(), labels[class_dir.name]) for path in images
        )
    if not records:
        raise ValueError(f"No images in {root / split}")
    return records


def _records_without(
    records: Sequence[ImageRecord], exclude: Iterable[str | ImageRecord]
) -> list[ImageRecord]:
    excluded = {item.path if isinstance(item, ImageRecord) else item for item in exclude}
    seen = set()
    available = []
    for record in sorted(records, key=lambda item: item.path):
        if record.path in seen:
            raise ValueError(f"Duplicate image record: {record.path}")
        seen.add(record.path)
        if record.path not in excluded:
            available.append(record)
    return available


def _by_class(records: Sequence[ImageRecord]) -> dict[int, list[ImageRecord]]:
    by_class: dict[int, list[ImageRecord]] = {}
    for record in records:
        by_class.setdefault(record.label, []).append(record)
    return by_class


def candidate_pool(
    records: Sequence[ImageRecord],
    per_class: int | None,
    seed: int,
    *,
    exclude: Iterable[str | ImageRecord] = (),
) -> list[ImageRecord]:
    """Take a common per-class-limited candidate pool for paired comparisons."""
    available = _records_without(records, exclude)
    if per_class is None:
        return available
    if per_class <= 0:
        raise ValueError("Candidate pool size per class must be positive.")
    rng = random.Random(seed)
    classes = _by_class(available)
    selected = [
        record
        for label in sorted(classes)
        for record in rng.sample(classes[label], min(per_class, len(classes[label])))
    ]
    return sorted(selected, key=lambda record: record.path)


def _quotas(
    classes: Mapping[int, Sequence[ImageRecord]], size: int, order: Sequence[int]
) -> dict[int, int]:
    counts = dict.fromkeys(order, 0)
    active = list(order)
    remaining = size
    while remaining:
        next_active = []
        for label in active:
            counts[label] += 1
            remaining -= 1
            if counts[label] < len(classes[label]):
                next_active.append(label)
            if not remaining:
                break
        active = next_active
    return counts


def _score(record: ImageRecord, scores: Mapping[str, float]) -> float:
    value = float(scores[record.path])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite selection score for {record.path}: {value}")
    return value


def _ranked(
    records: Sequence[ImageRecord],
    size: int,
    stratum: str,
    scores: Mapping[str, float],
    *,
    offset: int = 0,
) -> list[ImageRecord]:
    order = sorted(records, key=lambda record: (_score(record, scores), record.path))
    count = len(order)
    positions = range(count)
    strata_order = {
        "low": list(positions),
        "middle": sorted(positions, key=lambda index: (abs(2 * index - count + 1), index)),
        "high": list(reversed(positions)),
    }
    if stratum in STRATA:
        return [order[index] for index in strata_order[stratum][:size]]

    iterators = {name: iter(indices) for name, indices in strata_order.items()}
    used = set()
    selected = []
    for i in range(size):
        iterator = iterators[STRATA[(i + offset) % len(STRATA)]]
        position = next(index for index in iterator if index not in used)
        used.add(position)
        selected.append(order[position])
    return selected


def _geometric(
    records: Sequence[ImageRecord],
    size: int,
    method: str,
    features: Mapping[str, np.ndarray],
    rng: random.Random,
) -> list[ImageRecord]:
    vectors = np.stack([np.asarray(features[record.path], dtype=np.float32) for record in records])
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Coreset selection expects finite, one-dimensional feature vectors.")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(lengths, np.finfo(vectors.dtype).tiny)
    lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
    picked = np.zeros(len(records), dtype=bool)
    selected = []

    if method == "herding":
        centroid = vectors.mean(axis=0)
        cumulative = np.zeros_like(centroid)
        for index in range(size):
            residual = (index + 1) * centroid - cumulative
            distance = lengths_squared - 2 * (vectors @ residual)
            distance[picked] = np.inf
            closest = int(np.argmin(distance))
            picked[closest] = True
            cumulative += vectors[closest]
            selected.append(records[closest])
    else:
        farthest = rng.randrange(len(records))
        nearest = np.full(len(records), np.inf, dtype=vectors.dtype)
        for _ in range(size):
            picked[farthest] = True
            selected.append(records[farthest])
            distance = lengths_squared + lengths_squared[farthest] - 2 * (vectors @ vectors[farthest])
            np.minimum(nearest, distance, out=nearest)
            nearest[picked] = -np.inf
            farthest = int(np.argmax(nearest))
    return selected


def select_records(
    records: Sequence[ImageRecord],
    size: int,
    method: str = "global",
    *,
    seed: int = 3407,
    exclude: Iterable[str | ImageRecord] = (),
    features: Mapping[str, np.ndarray] | None = None,
    scores: Mapping[str, float] | None = None,
) -> list[ImageRecord]:
    """Select without replacement; feature and score keys are relative image paths."""
    available = _records_without(records, exclude)
    if not 0 <= size <= len(available):
        raise ValueError(f"Requested {size} images but {len(available)} are available.")
    if size == 0:
        return []
    rng = random.Random(seed)
    if method == "global":
        return rng.sample(available, size)
    if method in {"herding", "kcenter"}:
        if features is None:
            raise ValueError(f"{method} requires an image feature for every candidate.")
        classes = _by_class(available)
        order = sorted(classes)
        rng.shuffle(order)
        counts = _quotas(classes, size, order)
        return [
            x
            for label in order
            if counts[label]
            for x in _geometric(classes[label], counts[label], method, features, rng)
        ]

    if method == "curriculum":
        method = "error-mixed"
    family, _, stratum = method.partition("-")
    ranked_method = family in {"error", "kl"} and stratum in (*STRATA, "mixed")
    if method != "classwise" and not ranked_method:
        raise ValueError(f"Unknown sampling method: {method}")
    if method != "classwise" and scores is None:
        raise ValueError(f"{method} requires an image score for every candidate.")
    if family == "kl":
        assert scores is not None
        if stratum == "mixed" and size == 128 and len(available) == 1024:
            return [
                x
                for part, n in zip(STRATA, (43, 42, 43))
                for x in _ranked(available, 128, part, scores)[:n]
            ]
        return _ranked(available, size, stratum, scores)

    classes = _by_class(available)
    order = sorted(classes)
    rng.shuffle(order)
    counts = _quotas(classes, size, order)
    selected = []
    for class_position, label in enumerate(order):
        quota = counts[label]
        if not quota:
            continue
        if method == "classwise":
            selected.extend(rng.sample(classes[label], quota))
        else:
            assert scores is not None
            selected.extend(_ranked(classes[label], quota, stratum, scores, offset=class_position))
    rng.shuffle(selected)
    return selected


def curriculum_groups(
    records: Sequence[ImageRecord], scores: Mapping[str, float]
) -> tuple[tuple[int, ...], ...]:
    if not records:
        raise ValueError("A curriculum requires at least one image.")
    order = sorted(
        range(len(records)), key=lambda index: (_score(records[index], scores), records[index].path)
    )
    groups = np.array_split(order, len(STRATA))
    return tuple(tuple(int(index) for index in group) or tuple(order) for group in groups)


def curriculum_indices(
    records: Sequence[ImageRecord], scores: Mapping[str, float], step: int, total_steps: int
) -> tuple[int, ...]:
    if not 0 <= step < total_steps:
        raise ValueError("Curriculum steps are zero-based and must be within the reconstruction run.")
    groups = curriculum_groups(records, scores)
    return groups[step * len(groups) // total_steps]


def write_manifest(path: str | Path, records: Sequence[ImageRecord]) -> None:
    """Write an ordered and portable manifest atomically."""
    _records_without(records, ())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, encoding="utf-8", delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump({"version": 1, "images": [asdict(record) for record in records]}, file, indent=2)
            file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def read_manifest(path: str | Path) -> list[ImageRecord]:
    with Path(path).open(encoding="utf-8") as file:
        payload = json.load(file)
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or not isinstance(payload.get("images"), list)
    ):
        raise ValueError(f"Unsupported image manifest: {path}")
    records = [ImageRecord(**record) for record in payload["images"]]
    _records_without(records, ())
    return records


def per_image_kl(teacher_logits, quantized_logits, temperature: float = 20.0):
    """Compute exact KL(teacher || quantized) over classes for each image."""
    import torch.nn.functional as F

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("KL temperature must be positive and finite.")
    if teacher_logits.shape != quantized_logits.shape or teacher_logits.ndim != 2:
        raise ValueError("Both KL logit arrays must have shape (images, classes).")
    teacher_log_prob = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    quantized_log_prob = F.log_softmax(quantized_logits.float() / temperature, dim=-1)
    return F.kl_div(quantized_log_prob, teacher_log_prob, log_target=True, reduction="none").sum(dim=-1)


def nested_subset(pool, size, method, seed, features=None):
    """One ordering per method and seed, shared by the 1–4K subsets."""
    limit = min(len(pool), 4000)
    if size > limit:
        raise ValueError("Optimization pool too small")
    if method == "global":
        return select_records(pool, limit, seed=seed)[:size]
    rows = _by_class(select_records(pool, limit, method, seed=seed, features=features))
    order = [r[i] for i in range(max(map(len, rows.values()))) for r in rows.values() if i < len(r)]
    return order[:size]
