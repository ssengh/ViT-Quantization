"""LS-ViT block reconstruction and PCFO."""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .pcfo import _components, gate_passed, pcfo_correction, quadratic_score, spearman
from .quantization import (
    activation_parameters,
    quant_mode,
    reconstruction_blocks,
    rounding_parameters,
    rounding_regularizer,
    set_quant_mode,
)


@dataclass(frozen=True)
class ReconstructionConfig:
    steps: int = 20_000
    batch_size: int = 32
    alpha: float = 0.5
    beta: float = 0.0
    lam: float = 0.30
    ramp: int = 2_000
    curvature: str = "lsvit"
    seed: int = 3407
    temp: float = 20.0
    drop_prob: float = 0.5
    epsilon: float = 1e-8
    rounding_lr: float = 1e-3
    activation_lr: float = 4e-5
    rounding_weight: float = 0.01
    rounding_warmup: float = 0.2
    structure_steps: int = 200
    diagnostics: bool = False
    workers: int = 0
    max_blocks: int | None = None

    def __post_init__(self):
        if min(self.steps, self.batch_size, self.structure_steps) < 1:
            raise ValueError("Steps, structural fit steps and batch size must be positive.")
        if not 0 <= self.alpha <= 1 or not 0 <= self.drop_prob <= 1:
            raise ValueError("Alpha and the QDrop probability must be between zero and one.")
        if not 0 <= self.rounding_warmup < 1 or self.workers < 0:
            raise ValueError("Rounding warmup or the data-loader worker count is out of range.")
        if min(self.temp, self.epsilon) <= 0 or min(self.beta, self.lam, self.ramp) < 0:
            raise ValueError("Temperature, epsilon and PCFO settings are out of range.")
        if self.curvature not in {"lsvit", "joint-dplr", "anchor", "famo"}:
            raise ValueError(f"Unknown curvature: {self.curvature}")
        if self.max_blocks is not None and self.max_blocks < 1:
            raise ValueError("The block limit must be positive.")


def per_image_kl(logits, teacher_probabilities, temperature):
    log_probabilities = F.log_softmax(logits.float() / temperature, dim=-1)
    return F.kl_div(log_probabilities, teacher_probabilities, reduction="none").sum(dim=-1)


def _batches(images, config, device):
    if isinstance(images, torch.Tensor):
        for batch in images.split(config.batch_size):
            yield batch.to(device)
        return

    loader = DataLoader(
        images,
        batch_size=config.batch_size,
        num_workers=config.workers,
        generator=torch.Generator().manual_seed(config.seed),
    )
    for batch in loader:
        if isinstance(batch, dict):
            batch = batch["image"]
        elif isinstance(batch, (tuple, list)):
            batch = batch[0]
        yield batch.to(device)


class _TensorCache:
    """Preallocate the CPU cache after observing the first batch's shape."""

    def __init__(self, size):
        self.size = size
        self.used = 0
        self.data = None

    def add(self, batch):
        if self.data is None:
            self.data = torch.empty((self.size, *batch.shape[1:]), dtype=batch.dtype)
        self.data[self.used : self.used + len(batch)].copy_(batch.detach())
        self.used += len(batch)


class _PrefixReady(Exception):
    pass


def _prefix(model, block, batch):
    activation = None

    def stop(_block, inputs):
        nonlocal activation
        activation = inputs[0]
        raise _PrefixReady

    handle = block.register_forward_pre_hook(stop)
    try:
        try:
            model(batch)
        except _PrefixReady:
            return activation
    finally:
        handle.remove()
    raise RuntimeError("The model did not execute the requested block.")


def _suffix(model, block, batch, activation):
    def replace(_block, _inputs, _output):
        return activation

    handle = block.register_forward_hook(replace)
    try:
        return model(batch)
    finally:
        handle.remove()


def _collect_block_data(student, teacher, name, block, teacher_block, images, config, device):
    raw_inputs = _TensorCache(len(images))
    targets = _TensorCache(len(images))
    pure_inputs = _TensorCache(len(images))
    diag_num = diag_denom = rank_num = rank_denom = None
    is_head = name == "head" or name.startswith("head.")
    structural = config.curvature in {"joint-dplr", "anchor"} and not is_head
    fit_error = _TensorCache(len(images)) if structural else None
    fit_gradient = _TensorCache(len(images)) if structural else None
    use_pcfo = config.beta > 0 and _is_transformer(teacher_block)
    suffix_gradients = _TensorCache(len(images)) if use_pcfo else None
    pure_targets = _TensorCache(len(images)) if use_pcfo else None

    def capture(_block, inputs, output):
        raw_inputs.add(inputs[0])
        targets.add(output)

    handle = teacher_block.register_forward_hook(capture)
    try:
        for batch in _batches(images, config, device):
            start = raw_inputs.used
            with torch.no_grad():
                teacher_logits = teacher(batch)
                probability = F.softmax(teacher_logits.float() / config.temp, dim=-1)
                pure_input = _prefix(student, block, batch)
            end = raw_inputs.used
            pure_inputs.add(pure_input)
            if not is_head:
                # Release the capture hook while the teacher runs injected suffixes.
                handle.remove()
                raw_input = raw_inputs.data[start:end].to(device)
                raw_target = targets.data[start:end].to(device)
                with torch.no_grad():
                    quantized = block(raw_input)
                _, gradient = _suffix_gradient(
                    teacher, teacher_block, batch, quantized, probability, config.temp
                )
                error = (quantized - raw_target).float().flatten(1).abs()
                gradient = gradient.float().flatten(1).abs()
                pair = (error * gradient).sum(dim=-1)
                sums = (
                    (error * gradient).sum(dim=0),
                    error.square().sum(dim=0),
                    (gradient * pair.sqrt()[:, None]).sum(dim=0),
                    pair.sum(),
                )
                if diag_num is None:
                    diag_num, diag_denom, rank_num, rank_denom = sums
                else:
                    diag_num.add_(sums[0])
                    diag_denom.add_(sums[1])
                    rank_num.add_(sums[2])
                    rank_denom.add_(sums[3])
                if structural:
                    fit_error.add(error)
                    fit_gradient.add(gradient)
                if use_pcfo:
                    with torch.no_grad():
                        pure_target = teacher_block(pure_input)
                    _, signed_gradient = _suffix_gradient(
                        teacher, teacher_block, batch, pure_target, probability, config.temp
                    )
                    pure_targets.add(pure_target)
                    suffix_gradients.add(signed_gradient)
                handle = teacher_block.register_forward_hook(capture)
    finally:
        handle.remove()

    diagonal = rank_vector = fit_metric = None
    if diag_num is not None:
        diagonal = diag_num / diag_denom.clamp_min(config.epsilon)
        rank_vector = rank_num / rank_denom.clamp_min(config.epsilon)
        if structural:
            diagonal, rank_vector, fit_metric = _fit_structure(
                diagonal, rank_vector, fit_error.data, fit_gradient.data, config, device
            )
    return (
        raw_inputs.data,
        targets.data,
        pure_inputs.data,
        diagonal,
        rank_vector,
        fit_metric,
        pure_targets.data if use_pcfo else None,
        suffix_gradients.data if use_pcfo else None,
    )


def _suffix_gradient(teacher, teacher_block, batch, activation, probability, temperature):
    with torch.enable_grad():
        activation = activation.detach().requires_grad_(True)
        logits = _suffix(teacher, teacher_block, batch, activation)
        loss = per_image_kl(logits, probability, temperature)
        (gradient,) = torch.autograd.grad(loss.sum(), activation)
    return loss.detach(), gradient.detach()


def _fit_structure(diagonal, rank_vector, errors, gradients, config, device):
    """Fit the Hessian action in DPLR form, with optional fixed total diagonal."""
    anchored = config.curvature == "anchor"
    # Logit KL gradients can be very small. Optimize dimensionless variables so
    # a single Adam step does not overwhelm the LS estimates.
    diagonal_scale = diagonal.mean().clamp_min(config.epsilon)
    rank_scale = rank_vector.abs().mean().clamp_min(config.epsilon)
    limit = diagonal.sqrt() / rank_scale
    rank = torch.nn.Parameter(rank_vector.detach().clone() / rank_scale)
    weight = torch.nn.Parameter(diagonal.detach().clone() / diagonal_scale, requires_grad=not anchored)
    if anchored:
        with torch.no_grad():
            rank.clamp_(-limit, limit)
    optimizer = torch.optim.Adam([rank] if anchored else [weight, rank], lr=0.01)
    denom = max(float(torch.linalg.vector_norm(gradients).square()), config.epsilon)
    best_nmse = math.inf
    best_diagonal = diagonal
    best_rank = rank_vector
    unfit_nmse = None

    for step in range(config.structure_steps + 1):
        optimizer.zero_grad()
        nmse = 0.0
        incoming = errors.split(config.batch_size)
        responses = gradients.split(config.batch_size)
        for sample, target in zip(incoming, responses):
            sample, target = sample.to(device), target.to(device)
            u = rank * rank_scale
            d = diagonal - u.square() if anchored else weight * diagonal_scale
            residual = sample * d + (sample @ u)[:, None] * u - target
            error = residual.square().sum() / denom
            if step < config.structure_steps:
                error.backward()
            nmse += float(error.detach())

        if unfit_nmse is None:
            unfit_nmse = nmse
        if nmse < best_nmse:
            best_nmse = nmse
            best_rank = rank.detach() * rank_scale
            best_diagonal = (
                diagonal - best_rank.square() if anchored else weight.detach() * diagonal_scale
            )
        if step < config.structure_steps:
            optimizer.step()
            with torch.no_grad():
                if anchored:
                    rank.clamp_(-limit, limit)
                else:
                    weight.clamp_min_(0)

    return (
        best_diagonal.clamp_min_(0),
        best_rank,
        {
            "initial_hessian_action_nmse": unfit_nmse,
            "fitted_hessian_action_nmse": best_nmse,
        },
    )


def _rng_state(device):
    return {
        "cpu": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device):
    torch.random.set_rng_state(state["cpu"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _gradient_diagnostics(tasks, parameters):
    diagonal = torch.autograd.grad(tasks[0], parameters, retain_graph=True, allow_unused=True)
    ranked = torch.autograd.grad(tasks[1], parameters, retain_graph=True, allow_unused=True)
    diag_norm = math.sqrt(sum(float(g.detach().square().sum()) for g in diagonal if g is not None))
    rank_norm = math.sqrt(sum(float(g.detach().square().sum()) for g in ranked if g is not None))
    dot = sum(
        float((g.detach() * h.detach()).sum())
        for g, h in zip(diagonal, ranked)
        if g is not None and h is not None
    )
    cosine = dot / (diag_norm * rank_norm) if diag_norm and rank_norm else None
    return {
        "diagonal_gradient_norm": diag_norm,
        "rank1_gradient_norm": rank_norm,
        "gradient_cosine": cosine,
    }


class _FAMO:
    """Two normalized reconstruction terms balanced by relative log-loss progress."""

    def __init__(self, device, epsilon):
        self.logits = torch.zeros(2, device=device, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.logits], lr=0.025, weight_decay=1e-5)
        self.epsilon = epsilon

    def loss(self, tasks):
        probabilities = self.logits.detach().softmax(dim=0)
        safe_tasks = tasks + self.epsilon
        normalizer = (probabilities / safe_tasks).sum().detach()
        return 2 * (safe_tasks.log() * probabilities).sum() / normalizer

    def update(self, before, after):
        progress = (before.detach() + self.epsilon).log() - (after + self.epsilon).log()
        (gradient,) = torch.autograd.grad(self.logits.softmax(dim=0), self.logits, progress)
        self.optimizer.zero_grad()
        self.logits.grad = gradient
        self.optimizer.step()


def _is_transformer(block):
    return hasattr(block, "attn") and hasattr(block, "mlp")


def _pcfo_terms(block, pure_input, target, gradient, diagonal, ranked, initial, config):
    with quant_mode(block, "soft"):
        error = (block(pure_input) - target).float()
    q = quadratic_score(_components(error, diagonal, ranked), initial, config.alpha)
    signed = (error * gradient).flatten(1).sum(dim=-1)
    return q, signed


def _median_match(q, signed, epsilon):
    return torch.quantile(q, 0.5) / (torch.quantile(signed.abs(), 0.5) + epsilon)


@torch.no_grad()
def _training_kappa(
    block, pure_inputs, pure_targets, signed_gradients, diagonal, ranked, initial, config, device
):
    all_q, all_signed = [], []
    pure_batches = pure_inputs.split(config.batch_size)
    target_batches = pure_targets.split(config.batch_size)
    grad_batches = signed_gradients.split(config.batch_size)
    for pure, target, gradient in zip(pure_batches, target_batches, grad_batches):
        q, signed = _pcfo_terms(
            block,
            pure.to(device),
            target.to(device),
            gradient.to(device),
            diagonal,
            ranked,
            initial,
            config,
        )
        all_q.append(q)
        all_signed.append(signed)
    return _median_match(torch.cat(all_q), torch.cat(all_signed), config.epsilon)


def _choose_indices(step, size, config, curriculum):
    pool = None if curriculum is None else curriculum[min(step * 3 // config.steps, 2)]
    pool_size = size if pool is None else len(pool)
    positions = torch.randperm(pool_size)[: config.batch_size]
    return positions if pool is None else pool[positions]


def _reconstruct_block(student, teacher, name, block, images, config, device, curriculum):
    teacher_block = teacher.get_submodule(name)
    is_head = name == "head" or name.startswith("head.")
    rounding = list(rounding_parameters(block))
    activation = list(activation_parameters(block))
    active = rounding + activation
    if not active:
        return {}, {"block": name, "status": "no_trainable_quantizer"}
    for parameter in active:
        parameter.requires_grad_(True)

    set_quant_mode(block, "soft", config.drop_prob)
    data = _collect_block_data(student, teacher, name, block, teacher_block, images, config, device)
    raw, targets, pure, diagonal, ranked, fit, pcfo_target, pcfo_gradient = data
    w_optimizer = torch.optim.Adam(rounding, lr=config.rounding_lr) if rounding else None
    a_optimizer = torch.optim.Adam(activation, lr=config.activation_lr) if activation else None
    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(a_optimizer, config.steps) if activation else None
    )
    famo = _FAMO(device, config.epsilon) if config.curvature == "famo" and not is_head else None
    initial = kappa = None
    statistics = {"block": name}
    if fit:
        statistics.update(fit)

    for step in range(config.steps):
        idx = _choose_indices(step, len(images), config, curriculum)
        raw_batch, pure_batch = raw[idx].to(device), pure[idx].to(device)
        selected = torch.where(torch.rand_like(pure_batch) < config.drop_prob, raw_batch, pure_batch)
        before_forward = _rng_state(device) if famo else None
        for optimizer in (w_optimizer, a_optimizer):
            if optimizer:
                optimizer.zero_grad()
        output = block(selected)
        if is_head:
            # Preserve the upstream classifier reconstruction objective.
            loss = F.kl_div(
                F.log_softmax(output.float(), dim=-1),
                F.softmax(targets[idx].to(device).float(), dim=-1),
                reduction="batchmean",
            )
        else:
            reference = targets[idx].to(device).float()
            components = _components(output.float() - reference, diagonal, ranked)
            if initial is None:
                initial = components.detach().mean(dim=1).clamp_min(config.epsilon)
                if pcfo_target is not None:
                    kappa = _training_kappa(
                        block,
                        pure,
                        pcfo_target,
                        pcfo_gradient,
                        diagonal,
                        ranked,
                        initial,
                        config,
                        device,
                    )
            if config.diagnostics and step + 1 in (1, 500, 2000):
                diagnostics = _gradient_diagnostics(components.mean(dim=1) / initial, active)
                statistics.setdefault("gradients", {})[str(step + 1)] = diagnostics
            if famo:
                tasks = components.mean(dim=1) / initial
                loss = famo.loss(tasks)
            else:
                loss = quadratic_score(components, initial, config.alpha).mean()
            if kappa is not None:
                q, signed = _pcfo_terms(
                    block,
                    pure_batch,
                    pcfo_target[idx].to(device),
                    pcfo_gradient[idx].to(device),
                    diagonal,
                    ranked,
                    initial,
                    config,
                )
                ramp = min(step / config.ramp, 1.0) if config.ramp else 1.0
                loss = (
                    loss
                    + pcfo_correction(
                        q, signed, kappa, config.beta * ramp, config.lam, config.epsilon
                    ).mean()
                )

        warmup = config.rounding_warmup * config.steps
        if step + 1 >= warmup:
            progress = (step + 1 - warmup) / max(config.steps - warmup, 1)
            exponent = 2 + 18 * (1 - progress)
            loss = loss + config.rounding_weight * rounding_regularizer(block, exponent)

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite reconstruction loss in {name} at step {step + 1}.")
        loss.backward()
        for optimizer in (w_optimizer, a_optimizer):
            if optimizer:
                optimizer.step()
        if schedule:
            schedule.step()
        if famo:
            next_rng = _rng_state(device)
            try:
                _restore_rng(before_forward, device)
                with torch.no_grad():
                    updated = _components(block(selected).float() - reference, diagonal, ranked)
                    updated = updated.mean(dim=1) / initial
            finally:
                _restore_rng(next_rng, device)
            famo.update(tasks, updated)

    statistics["last_loss"] = float(loss.detach())
    if kappa is not None:
        statistics["kappa"] = float(kappa)
    if famo:
        statistics["famo_weights"] = famo.logits.detach().softmax(dim=0).cpu().tolist()
    for parameter in active:
        parameter.requires_grad_(False)
        parameter.grad = None
    set_quant_mode(block, "hard")
    curvature = {}
    if initial is not None:
        curvature.update(diagonal=diagonal.cpu(), rank=ranked.cpu(), initial=initial.cpu())
    return curvature, statistics


def _load_checkpoint(path, map_location):
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("version") != 1:
        raise ValueError(f"Unsupported reconstruction checkpoint: {path}")
    return payload


def load_reconstruction_checkpoint(student, path, map_location="cpu"):
    payload = _load_checkpoint(path, map_location)
    student.load_state_dict(payload["state_dict"])
    set_quant_mode(student, "hard")
    return payload["metadata"]


def _save_checkpoint(path, student, metadata, signature, device):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(
        {
            "version": 1,
            "state_dict": student.state_dict(),
            "signature": signature,
            "metadata": metadata,
            "rng": _rng_state(device),
        },
        temporary,
    )
    os.replace(temporary, path)


def reconstruct(
    student,
    teacher,
    images,
    config,
    *,
    checkpoint=None,
    logger=None,
    curriculum=None,
    run_key=None,
    device=None,
):
    """Optimize in block order; a checkpoint records all completed block updates."""
    device = torch.device(device) if device is not None else next(student.parameters()).device
    student.eval().requires_grad_(False)
    teacher.eval().requires_grad_(False)
    if len(images) == 0:
        raise ValueError("Reconstruction needs at least one image.")
    blocks = reconstruction_blocks(student)
    all_names = [name for name, _ in blocks]
    if config.max_blocks is not None:
        blocks = blocks[: config.max_blocks]
    if not blocks:
        raise ValueError("The model has no recognized quantized reconstruction blocks.")
    if curriculum is not None:
        curriculum = [torch.as_tensor(group, dtype=torch.long) for group in curriculum]
        if len(curriculum) != 3 or any(group.ndim != 1 or not len(group) for group in curriculum):
            raise ValueError("A curriculum needs three nonempty image index groups.")
        indices = torch.cat(curriculum)
        if not torch.equal(indices.sort().values, torch.arange(len(images))):
            raise ValueError("The three curriculum groups must partition the optimization images.")

    signature = {
        "config": asdict(config),
        "image_count": len(images),
        "blocks": all_names,
        "curriculum": [group.tolist() for group in curriculum] if curriculum is not None else None,
        "run_key": run_key,
    }
    metadata = {
        "completed": False,
        "next_block": 0,
        "curvature": {},
        "history": [],
        "blocks": [name for name, _ in blocks],
    }
    set_quant_mode(student, "raw")
    torch.manual_seed(config.seed)
    if checkpoint is not None and Path(checkpoint).is_file():
        payload = _load_checkpoint(checkpoint, "cpu")
        if payload["signature"] != signature:
            raise ValueError("The saved reconstruction used a different configuration or manifest.")
        student.load_state_dict(payload["state_dict"])
        metadata = payload["metadata"]
        _restore_rng(payload["rng"], device)
        for _, block in blocks[: metadata["next_block"]]:
            set_quant_mode(block, "hard")

    if metadata["completed"]:
        set_quant_mode(student, "hard")
        return metadata

    for index in range(metadata["next_block"], len(blocks)):
        name, block = blocks[index]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        curvature, statistics = _reconstruct_block(
            student, teacher, name, block, images, config, device, curriculum
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            statistics["peak_gpu_mib_so_far"] = torch.cuda.max_memory_allocated(device) / 2**20
        statistics["seconds"] = time.perf_counter() - started
        metadata["curvature"][name] = curvature
        metadata["history"].append(statistics)
        metadata["next_block"] = index + 1
        metadata["completed"] = index + 1 == len(blocks)
        if checkpoint is not None:
            _save_checkpoint(checkpoint, student, metadata, signature, device)
        if logger is not None:
            logger(statistics)

    set_quant_mode(student, "hard")
    return metadata


def _gate_scores(
    student,
    teacher,
    block,
    teacher_block,
    images,
    diagonal,
    ranked,
    initial,
    config,
    device,
    *,
    score_actual,
):
    all_q, all_signed, actual = [], [], []
    for batch in _batches(images, config, device):
        with torch.no_grad():
            probability = F.softmax(teacher(batch).float() / config.temp, dim=-1)
            pure_input = _prefix(student, block, batch)
            ref = teacher_block(pure_input)
            quantized = block(pure_input)
        base_loss, gradient = _suffix_gradient(
            teacher, teacher_block, batch, ref, probability, config.temp
        )
        error = (quantized - ref).float()
        all_q.append(quadratic_score(_components(error, diagonal, ranked), initial, config.alpha).cpu())
        all_signed.append((error * gradient).flatten(1).sum(dim=-1).cpu())
        if score_actual:
            with torch.no_grad():
                quant_logits = _suffix(teacher, teacher_block, batch, quantized)
                quant_loss = per_image_kl(quant_logits, probability, config.temp)
            actual.append((quant_loss - base_loss).cpu())
    return torch.cat(all_q), torch.cat(all_signed), torch.cat(actual) if score_actual else None


def run_gate(student, teacher, optimization_images, gate_images, config):
    """Rank per-image suffix KL changes with Q and bounded Q+C on held-out images."""
    if not len(optimization_images) or not len(gate_images):
        raise ValueError("The gate requires nonempty optimization and held-out datasets.")
    student.eval().requires_grad_(False)
    teacher.eval().requires_grad_(False)
    set_quant_mode(student, "hard")
    device = next(student.parameters()).device
    rows = []

    for name, block in reconstruction_blocks(student):
        teacher_block = teacher.get_submodule(name)
        if not _is_transformer(teacher_block):
            continue
        if config.max_blocks is not None and len(rows) >= config.max_blocks:
            break
        # Fit on the calibrated model. No validation labels or held-out samples enter this fit.
        data = _collect_block_data(
            student,
            teacher,
            name,
            block,
            teacher_block,
            optimization_images,
            replace(config, beta=0),
            device,
        )
        raw, target, _, diagonal, ranked = data[:5]
        with torch.no_grad():
            anchor = block(raw[: config.batch_size].to(device)) - target[: config.batch_size].to(device)
            initial = _components(anchor.float(), diagonal, ranked).mean(1).clamp_min(config.epsilon)
        del data, raw, target
        q, signed, _ = _gate_scores(
            student,
            teacher,
            block,
            teacher_block,
            optimization_images,
            diagonal,
            ranked,
            initial,
            config,
            device,
            score_actual=False,
        )
        kappa = _median_match(q, signed, config.epsilon)
        q, signed, actual = _gate_scores(
            student,
            teacher,
            block,
            teacher_block,
            gate_images,
            diagonal,
            ranked,
            initial,
            config,
            device,
            score_actual=True,
        )
        improved = q + pcfo_correction(q, signed, kappa, config.beta, config.lam, config.epsilon)
        q_rho = spearman(q.numpy(), actual.numpy())
        pcfo_rho = spearman(improved.numpy(), actual.numpy())
        delta = pcfo_rho - q_rho if q_rho is not None and pcfo_rho is not None else None
        rows.append(
            {
                "block": name,
                "spearman_q": q_rho,
                "spearman_pcfo": pcfo_rho,
                "delta": delta,
                "kappa": float(kappa),
            }
        )

    differences = [row["delta"] for row in rows if row["delta"] is not None]
    median = float(np.median(differences)) if differences else None
    wins = sum(delta > 0 for delta in differences)
    return {
        "blocks": rows,
        "median_delta": median,
        "winning_blocks": wins,
        "total_blocks": len(rows),
        "defined_blocks": len(differences),
        "go": gate_passed(median, wins, len(rows)),
    }
