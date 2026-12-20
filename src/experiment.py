import fcntl
import json
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, replace

import numpy as np
import torch

from . import quantization as quant
from .dataset import (
    ImageDataset,
    dataset_fingerprint,
    loader,
    model_and_transform,
    open_dataset,
)
from .paths import project_path, stable_hash, write_json
from .pcfo import _components
from .profiles import PROFILES
from .reconstruction import (
    ReconstructionConfig,
    _collect_block_data,
    load_reconstruction_checkpoint,
    reconstruct,
    run_gate,
)
from .sampling import (
    candidate_pool,
    curriculum_groups,
    nested_subset,
    per_image_kl,
    read_manifest,
    select_records,
    write_manifest,
)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _paths(records):
    return [record.path for record in records]


@contextmanager
def _run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Experiment already running: {directory.name}") from None
        yield


def _json_object(value):
    if isinstance(value, dict):
        return {key: _json_object(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_object(item) for item in value]
    if isinstance(value, np.generic):
        return _json_object(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    totals = [0, 0, 0]
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits during validation")
        predictions = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
        matches = predictions.eq(labels.unsqueeze(1))
        totals[0] += matches[:, 0].sum().item()
        totals[1] += matches.any(dim=1).sum().item()
        totals[2] += labels.numel()
    if not totals[2]:
        raise ValueError("Validation loader is empty")
    return {
        "top1": 100 * totals[0] / totals[2],
        "top5": 100 * totals[1] / totals[2],
        "examples": totals[2],
    }


def _error_scores(teacher, student, batches, device, bootstrap, config):
    """Mean within-target percentile over patch embedding, transformer blocks and head."""
    curvature = {}
    blocks = quant.reconstruction_blocks(student)
    for name, block in blocks:
        if name in ("head", "head.fc"):
            continue
        fit = _collect_block_data(
            student, teacher, name, block, teacher.get_submodule(name), bootstrap, config, device
        )
        curvature[name] = fit[3:5]
        del fit
    outputs, hooks, matrix = {}, [], []

    def capture(name):
        def score(_module, inputs, target):
            predicted = student.get_submodule(name)(inputs[0])
            if name in curvature:
                entries = _components(predicted.float() - target.float(), *curvature[name])
                outputs[name] = entries.sum(0)
            else:
                outputs[name] = per_image_kl(target, predicted, temperature=1.0)

        return score

    try:
        for name, _ in blocks:
            hooks.append(teacher.get_submodule(name).register_forward_hook(capture(name)))
        with torch.inference_mode():
            for images, _ in batches:
                teacher(images.to(device))
                matrix.append(torch.stack([outputs[name] for name, _ in blocks], 1).cpu())
    finally:
        for handle in hooks:
            handle.remove()
    values = torch.cat(matrix).numpy()
    # Average ties so equal errors do not acquire an advantage based on their filename.
    ranks = []
    for column in values.T:
        _, inv, counts = np.unique(column, return_inverse=True, return_counts=True)
        ranks.append((counts.cumsum() - (counts - 1) / 2)[inv] / len(column))
    return np.mean(ranks, axis=0).tolist()


class ExperimentSuite:
    def __init__(
        self,
        data_root,
        run_root,
        *,
        device,
        batch_size=32,
        workers=0,
        smoke=False,
        steps=None,
        max_blocks=None,
        seed=3407,
        large_threshold=None,
    ):
        self.seed, self.large_threshold = seed, large_threshold
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable to this process. Use an approved GPU-enabled runner or run smoke on CPU."
            )
        self.root, self.train, self.val = open_dataset(data_root, full=not smoke)
        self.run_root = project_path(run_root)
        self.dataset_id = dataset_fingerprint(self.train, self.val)
        self.batch_size, self.workers, self.smoke = batch_size, workers, smoke
        self.steps, self.max_blocks = steps, max_blocks
        self.selection_cache = {}
        self.result_cache = {}
        self.in_progress = set()

    def batches(self, records, transform):
        return loader(self.root, records, transform, self.batch_size, self.device, self.workers)

    def _settings(self, profile):
        profile = replace(profile, seed=self.seed)
        if self.smoke:
            profile = replace(profile, calibration_size=4, optimization_size=8, gate_size=8, ramp=1)
        if self.steps is not None:
            profile = replace(profile, steps=self.steps)
        return profile

    def _student(self, teacher, profile):
        import copy

        reparam = profile.reparam
        if reparam == "default":
            reparam = "mean" if profile.weight_bits == profile.activation_bits else "none"
        activation = profile.quantizer
        student = copy.deepcopy(teacher)
        return quant.quantize_model(
            student, profile.weight_bits, profile.activation_bits, activation=activation, reparam=reparam
        )

    def _calibrate(self, teacher, profile, records, transform):
        student = self._student(teacher, profile)
        calibration = loader(
            self.root,
            records,
            transform,
            profile.calibration_batch or self.batch_size,
            self.device,
            self.workers,
        )
        quant.calibrate_model(student, calibration, self.device)
        if profile.quantizer == "adalog-plus":
            quant.refine_adalog(
                student, self.batches(records, transform), self.device, profile.fixed_split
            )
        quant.set_quant_mode(student, "hard")
        return student

    def _features(self, teacher, records, transform, model_name):
        key = ("features", model_name, stable_hash(_paths(records)))
        if key not in self.selection_cache:
            chunks = []
            with torch.inference_mode():
                for images, _ in self.batches(records, transform):
                    features = teacher.forward_features(images.to(self.device))
                    chunks.append(teacher.forward_head(features, pre_logits=True).cpu().float().numpy())
            self.selection_cache[key] = dict(zip(_paths(records), np.concatenate(chunks), strict=True))
        return self.selection_cache[key]

    def _scores(self, teacher, profile, calibration, records, transform, *, exact_kl):
        key = (
            "kl" if exact_kl else "nmse",
            profile.model,
            profile.weight_bits,
            profile.activation_bits,
            profile.quantizer,
            profile.reparam,
            stable_hash(_paths(calibration)),
            stable_hash(_paths(records)),
        )
        if key not in self.selection_cache:
            student = self._calibrate(teacher, profile, calibration, transform)
            if exact_kl:
                scores = []
                with torch.inference_mode():
                    for images, _ in self.batches(records, transform):
                        x = images.to(self.device)
                        scores.extend(per_image_kl(teacher(x), student(x), temperature=1).cpu().tolist())
            else:
                bootstrap = ImageDataset(self.root, calibration, transform)
                scores = _error_scores(
                    teacher,
                    student,
                    self.batches(records, transform),
                    self.device,
                    bootstrap,
                    self._config(profile),
                )
            self.selection_cache[key] = dict(zip(_paths(records), scores, strict=True))
        return self.selection_cache[key]

    def _manifests(self, teacher, profile, transform):
        seed = profile.seed
        n, k = profile.optimization_size, profile.calibration_size
        family = profile.family
        scores = None
        extra = {}
        bootstrap = select_records(self.train, k, seed=seed)
        if family in ("coreset", "fixed"):
            exclude = bootstrap if family == "fixed" else []
            pool = candidate_pool(self.train, 32, seed, exclude=exclude)
            features = (
                self._features(teacher, pool, transform, profile.model)
                if profile.sampling in ("herding", "kcenter")
                else None
            )
            optimization = nested_subset(pool, n, profile.sampling, seed, features)
            calibration = (
                bootstrap
                if family == "fixed"
                else select_records(optimization[: min(n, 1000)], k, seed=seed + 2)
            )
        elif family == "exact-kl":
            optimization = select_records(self.train, n, seed=seed + 1, exclude=bootstrap)
            extra["bootstrap"] = bootstrap
            if profile.calibration_sampling != "global":
                scores = self._scores(
                    teacher, profile, bootstrap, optimization, transform, exact_kl=True
                )
            calibration = select_records(
                optimization, k, profile.calibration_sampling, seed=seed + 2, scores=scores
            )
        elif family in ("error", "global-error"):
            pool = candidate_pool(self.train, 32, seed, exclude=bootstrap)
            method = profile.sampling
            if method.startswith("error-") or method == "curriculum":
                scores = self._scores(teacher, profile, bootstrap, pool, transform, exact_kl=False)
                if family == "global-error" and method not in ("curriculum", "error-mixed"):
                    method = method.replace("error-", "kl-")
            if family == "global-error" and method in ("curriculum", "error-mixed"):
                ranked = sorted(pool, key=lambda r: scores[r.path])
                rng = random.Random(seed)
                optimization = [
                    r for part in np.array_split(ranked, 8) for r in rng.sample(list(part), n // 8)
                ]
                rng.shuffle(optimization)
            else:
                optimization = select_records(pool, n, method, seed=seed, scores=scores)
            calibration = select_records(optimization, k, seed=seed + 2)
            extra["bootstrap"] = bootstrap
        else:
            calibration = select_records(self.train, k, profile.calibration_sampling, seed=seed)
            optimization = select_records(
                self.train, n, profile.sampling, seed=seed + 1, exclude=calibration
            )
        gate = select_records(
            self.train,
            profile.gate_size,
            seed=seed + 3,
            exclude=calibration + optimization + extra.get("bootstrap", []),
        )
        return dict(calibration=calibration, optimization=optimization, gate=gate, **extra), scores

    def _checkpoint(self, teacher, *, baseline):
        configuration = self._settings(PROFILES[baseline])
        student = self._student(teacher, configuration)
        return student, load_reconstruction_checkpoint(
            student, self.run_root / baseline / "checkpoint.pt"
        )

    def _config(self, profile):
        return ReconstructionConfig(
            steps=profile.steps,
            batch_size=profile.optimization_batch or self.batch_size,
            alpha=profile.alpha,
            beta=profile.beta,
            lam=profile.lam,
            ramp=profile.ramp,
            curvature=profile.curvature,
            seed=profile.seed,
            max_blocks=self.max_blocks,
            workers=self.workers,
            diagnostics=profile.family == "curvature-ratio",
            structure_steps=2 if self.smoke else 200,
        )

    def run(self, name):
        if name in self.result_cache:
            return self.result_cache[name]
        profile = self._settings(PROFILES[name])
        if name in self.in_progress:
            raise RuntimeError(f"Cyclic experiment dependency: {name}")
        self.in_progress.add(name)
        try:
            result = self._run(profile)
            self.result_cache[name] = result
            return result
        finally:
            self.in_progress.remove(name)

    def _run(self, profile):
        folder = self.run_root / profile.name
        dependency = profile.baseline if profile.analysis in {"gate", "oracle"} else None
        if profile.analysis == "oracle":
            self.run(dependency)
        gate = self.run(profile.gate_from)["gate"] if profile.gate_from else None
        with _run_lock(folder):
            teacher, transform, weight_hash = model_and_transform(
                profile.model, seed=profile.seed, smoke=self.smoke
            )
            teacher = teacher.to(self.device).requires_grad_(False)
            settings = {
                "profile": asdict(profile),
                "weight_sha256": weight_hash,
                "dataset_sha256": self.dataset_id,
                "large_threshold": self.large_threshold,
                "smoke": self.smoke,
                "batch_size": self.batch_size,
                "max_blocks": self.max_blocks,
                "software": self._versions(),
                "device": str(self.device),
            }
            identity = stable_hash(settings)
            self._record_settings(folder, settings, identity)
            protocol = folder / "protocol.json"
            if not protocol.is_file():
                write_json(
                    protocol,
                    {
                        "reconstruction": asdict(self._config(profile)),
                        "preprocessing": str(transform),
                        "torch_cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(self.device)
                        if self.device.type == "cuda"
                        else None,
                    },
                )
            path = folder / "metrics.json"
            if path.is_file():
                return json.loads(path.read_text())
            seed_all(profile.seed)
            start = time.monotonic()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            if profile.analysis == "oracle":
                manifests = {
                    name: read_manifest(self.run_root / dependency / f"{name}.json")
                    for name in ("calibration", "optimization", "gate")
                }
                scores = None
            else:
                manifests, scores = self._manifests(teacher, profile, transform)
            for name, records in manifests.items():
                self._record_manifest(folder / f"{name}.json", records)
            metrics = self._measure(profile, folder, teacher, transform, manifests, scores, dependency)
            if gate is not None:
                metrics["gate_passed"] = gate["go"]
            metrics.update(
                {
                    "profile": profile.name,
                    "smoke": self.smoke,
                    "elapsed_seconds": time.monotonic() - start,
                }
            )
            if self.device.type == "cuda":
                metrics["peak_gpu_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
            write_json(path, _json_object(metrics))
            return metrics

    @staticmethod
    def _record_settings(folder, settings, identity):
        path = folder / "setting.json"
        if path.is_file() and json.loads(path.read_text())["identity"] != identity:
            raise ValueError(
                f"Experiment settings changed. Choose a fresh run directory for {folder.name}."
            )
        if not path.is_file():
            write_json(path, {"identity": identity, **settings})

    @staticmethod
    def _record_manifest(path, records):
        if path.exists():
            if read_manifest(path) != records:
                raise ValueError(f"Recomputed manifest differs from {path}")
        else:
            write_manifest(path, records)

    @staticmethod
    def _versions():
        import timm
        import torchvision

        return {
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "timm": timm.__version__,
            "numpy": np.__version__,
        }

    def _measure(self, profile, folder, teacher, transform, manifests, scores, dependency):
        opt_data = ImageDataset(self.root, manifests["optimization"], transform)
        if profile.analysis == "gate":
            student = self._calibrate(teacher, profile, manifests["calibration"], transform)
            gate_data = ImageDataset(self.root, manifests["gate"], transform)
            return {"gate": run_gate(student, teacher, opt_data, gate_data, self._config(profile))}
        if profile.analysis == "oracle":
            student, _ = self._checkpoint(teacher, baseline=dependency)
            used = [x for part in manifests.values() for x in part]
            subset = select_records(
                self.train, 8 if self.smoke else 5000, seed=profile.seed + 4, exclude=used
            )
            self._record_manifest(folder / "diagnostic.json", subset)
            before = evaluate(student, self.batches(subset, transform), self.device)
            with quant.attention_oracle(
                student, profile.intervention, reference=teacher, large_threshold=self.large_threshold
            ):
                after = evaluate(student, self.batches(subset, transform), self.device)
            return dict(after, baseline=before, delta_pp=after["top1"] - before["top1"])
        student = self._calibrate(teacher, profile, manifests["calibration"], transform)
        batches = self.batches(self.val, transform)
        before = evaluate(student, batches, self.device)
        diagnostic = {}
        if profile.analysis == "attention":
            diagnostic["split_delta"] = [
                float(m.prob.top_split)
                for m in student.modules()
                if isinstance(m, quant.AttentionOperands)
            ]
            diagnostic["calibration_nmse"] = quant.attention_nmse(
                student, teacher, self.batches(manifests["calibration"], transform), self.device
            )
        anneal = (
            curriculum_groups(manifests["optimization"], scores)
            if profile.sampling == "curriculum"
            else None
        )
        seed_all(profile.seed)

        def log_block(record):
            with (folder / "blocks.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(_json_object(record), ensure_ascii=False, allow_nan=False) + "\n")
            print(f"{profile.name} {record.get('block', record.get('name', ''))}", flush=True)

        reconstruction = reconstruct(
            student,
            teacher,
            opt_data,
            self._config(profile),
            checkpoint=folder / "checkpoint.pt",
            logger=log_block,
            curriculum=anneal,
            run_key=stable_hash(_paths(manifests["optimization"])),
        )
        metrics = {**diagnostic, "calibrated": before, **evaluate(student, batches, self.device)}
        metrics["reconstruction_seconds"] = sum(block["seconds"] for block in reconstruction["history"])
        peaks = [
            block["peak_gpu_mib_so_far"]
            for block in reconstruction["history"]
            if "peak_gpu_mib_so_far" in block
        ]
        if peaks:
            metrics["reconstruction_peak_gpu_mib"] = max(peaks)
        if profile.analysis == "attention" or profile.quantizer == "adalog-plus":
            metrics["attention_nmse"] = quant.attention_nmse(
                student, teacher, self.batches(manifests["gate"], transform), self.device
            )
        return metrics
