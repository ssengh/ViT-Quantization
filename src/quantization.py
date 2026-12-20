"""Device-aware fake quantization for the DeiT and Swin reproduction."""

import math
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

ACTIVATIONS = {
    "uniform",
    "twin-uniform",
    "adalog",
    "adalog-plus",
    "v2sf",
    "tanq",
    "tulq",
    "hluq",
}
MODES = {"raw", "calibrate", "soft", "hard"}
ORACLES = {
    "remove-near-zero",
    "remove-near-one",
    "restore-l-region",
    "restore-row-max",
    "remove-row",
    "remove-random",
    "remove-near-one-normalized",
}
EPS = 1e-8
GAMMA, ZETA = -0.1, 1.1


def _positive(x):
    return x.clamp_min(max(EPS, torch.finfo(x.dtype).tiny))


def _round(x, soft):
    rounded = x.round()
    return x + (rounded - x).detach() if soft else rounded


def _indices(x, scale, zero, levels, soft):
    return (_round(x / _positive(scale), soft) + zero).clamp(0, levels)


def _affine_grid(x, scale, zero, levels, soft):
    scale = _positive(scale)
    return (_indices(x, scale, zero, levels, soft) - zero) * scale


def _adalog(x, scale, shift, q, levels, soft):
    scale = _positive(scale)
    ratio = q / 37
    normalized = ((x + shift) / scale).clamp(min=max(1e-15, torch.finfo(x.dtype).tiny), max=1)
    index = _round(-normalized.log2() / ratio, soft)
    bounded = index.clamp(0, levels) * ratio
    if soft:
        value = torch.exp2(-bounded)
    else:
        # AdaLog uses a dyadic mantissa table in its hard forward.
        mantissa_levels = 2 * levels
        integer = bounded.floor()
        mantissa = torch.exp2(integer - bounded)
        value = torch.exp2(-integer) * (mantissa * mantissa_levels).round() / mantissa_levels
    return torch.where(index < levels, value * scale, 0) - shift


def split_grid(scale, q, levels, delta):
    """Allocate one code to zero, then move a low code into the top interval."""
    positions = torch.arange(levels, device=scale.device, dtype=scale.dtype)
    exponent = positions * (q / 37)
    integer = exponent.floor()
    positive = (
        torch.exp2(-integer) * (torch.exp2(integer - exponent) * (2 * levels)).round() / (2 * levels)
    ).flip(0)
    extra = positive[-2] + delta * (positive[-1] - positive[-2])
    adjusted = torch.cat((positive[1:-1], extra[None], positive[-1:]))
    selected = torch.where(delta > 0, adjusted, positive)
    return torch.cat((scale.new_zeros(1), selected)) * _positive(scale)


def _top_split(x, scale, q, levels, delta, soft):
    grid = split_grid(scale, q, levels, delta)
    index = torch.bucketize(x.contiguous(), (grid[:-1] + grid[1:]) * 0.5)
    out = grid[index]
    return out + (x - x.detach()) if soft else out


def _twin_uniform(x, scale, shift, split, levels, soft):
    # Half of the codes are reserved for each range.
    steps = (levels + 1) // 2 - 1
    lower_step = _positive((split + shift) / steps)
    upper_step = _positive((scale - split) / steps)
    lower = _round((x + shift) / lower_step, soft).clamp(0, steps) * lower_step - shift
    upper = _round((x - split) / upper_step, soft).clamp(0, steps) * upper_step + split
    return torch.where(x < split, lower, upper)


def _value_two_scale(x, scale, gap, levels, signed, soft):
    bits = int(math.log2(levels + 1))
    payload = 2 ** (bits - 1 - int(signed)) - 1
    if payload <= 0:
        return _affine_grid(x, scale, torch.ones_like(scale), levels, soft)
    magnitude = x.abs() if signed else x.clamp_min(0)
    small = _round(magnitude / _positive(scale), soft)
    large_scale = scale * gap
    large = _round(magnitude / _positive(large_scale), soft)
    value = torch.where(small <= payload, small * scale, large.clamp(0, payload) * large_scale)
    return value * x.sign() if signed else value


def _tan_grid(x, scale, zero, a, center, levels, soft):
    encoded = (a * (x - center)).clamp(-1.56, 1.56).tan()
    return (_affine_grid(encoded, scale, zero, levels, soft).atan() / a + center).clamp(0, 1)


def _truncated_log(x, scale, zero, shift, levels, soft):
    encoded = -(x.clamp_min(0) + shift).log2()
    return (torch.exp2(-_affine_grid(encoded, scale, zero, levels, soft)) - shift).clamp(0, 1)


def _hybrid_grid(x, scale, shift, split, log_codes, levels, soft):
    shifted = (x + shift).clamp_min(0)
    log_index = _round(-(shifted / _positive(split)).clamp_min(EPS).log2(), soft)
    log_part = split * torch.exp2(-torch.minimum(log_index.clamp_min(0), log_codes - 1))
    step = _positive((scale - split) / (levels + 1 - log_codes))
    uniform_index = _round((shifted - split) / step, soft).clamp_min(1)
    uniform_part = split + torch.minimum(uniform_index, levels + 1 - log_codes) * step
    return torch.where(shifted <= split, log_part, uniform_part) - shift


def _specialization(name, site):
    if name == "adalog-plus":
        return "adalog"
    if name in ("tanq", "tulq") and site != "softmax":
        return "adalog"
    if name == "hluq" and site != "gelu":
        return "adalog"
    return name


class ActivationQuantizer(nn.Module):
    def __init__(self, bits, kind="uniform", site="linear", groups=1):
        super().__init__()
        self.mode = "raw"
        self.drop_prob = 0.0
        self.bits = bits
        self.levels = 2**bits - 1
        self.kind = kind
        self.site = site
        self.groups = groups
        self.scale = nn.Parameter(torch.ones(groups), requires_grad=False)
        self.register_buffer("zero", torch.zeros(groups))
        self.register_buffer("shift", torch.zeros(groups))
        self.register_buffer("shape", torch.ones(groups))
        self.register_buffer("split", torch.zeros(groups))
        self.register_buffer("top_split", torch.tensor(0.0))
        self._samples = []

    def _expand(self, value, x):
        if self.groups == 1:
            return value[0]
        return value.view(1, -1, *([1] * (x.ndim - 2)))

    def _quantize(self, x, soft):
        scale = self._expand(self.scale, x)
        zero = self._expand(self.zero, x)
        shift = self._expand(self.shift, x)
        shape = self._expand(self.shape, x)
        split = self._expand(self.split, x)
        if self.kind == "adalog":
            if self.site == "softmax":
                return _top_split(x, scale, shape, self.levels, self.top_split, soft)
            return _adalog(x, scale, shift, shape, self.levels, soft)
        if self.kind == "twin-uniform":
            return _twin_uniform(x, scale, shift, split, self.levels, soft)
        if self.kind == "v2sf":
            return _value_two_scale(x, scale, shape, self.levels, self.site == "gelu", soft)
        if self.kind == "tanq":
            return _tan_grid(x, scale, zero, shape, shift, self.levels, soft)
        if self.kind == "tulq":
            return _truncated_log(x, scale, zero, shift, self.levels, soft)
        if self.kind == "hluq":
            return _hybrid_grid(x, scale, shift, split, shape, self.levels, soft)
        return _affine_grid(x, scale, zero, self.levels, soft)

    def forward(self, x):
        if self.mode == "calibrate":
            self.observe(x)
        if self.mode in ("raw", "calibrate"):
            return x
        soft = self.mode == "soft"
        quantized = self._quantize(x, soft)
        if soft and self.drop_prob:
            return torch.where(torch.rand_like(x) < self.drop_prob, x, quantized)
        return quantized

    @torch.no_grad()
    def observe(self, x):
        data = x.detach()
        if self.groups > 1:
            data = data.movedim(1, 0).reshape(self.groups, -1)
        else:
            data = data.reshape(1, -1)
        # Each minibatch contributes even if it contains more tokens than the budget.
        stride = max(1, math.ceil(data.shape[-1] / 2048))
        self._samples.append(data[:, ::stride].float().cpu())

    @staticmethod
    def _uniform_candidates(x, levels, nonnegative=False):
        caps = torch.tensor((0.97, 0.99, 0.995, 0.999, 1.0), device=x.device)
        high = torch.quantile(x, caps, dim=-1).clamp_min(0)
        low = torch.zeros_like(high) if nonnegative else torch.quantile(x, 1 - caps, dim=-1).clamp_max(0)
        scale = _positive((high - low) / levels)
        zero = (-low / scale).round().clamp(0, levels)
        return scale, zero

    def _fit_uniform(self, x):
        scale, zero = self._uniform_candidates(x, self.levels, self.site == "softmax")
        out = _affine_grid(x[None], scale[..., None], zero[..., None], self.levels, False)
        winners = (out - x).square().mean(-1).argmin(0, keepdim=True)
        self.scale.copy_(scale.gather(0, winners)[0])
        self.zero.copy_(zero.gather(0, winners)[0])

    def _fit_special(self, x):
        high = x.amax().clamp_min(EPS)
        low_shift = (-x.amin()).clamp_min(0)
        zero = x.new_zeros(())
        one = x.new_ones(())
        candidates = []
        if self.kind == "adalog":
            scales = (
                (one,)
                if self.site == "softmax"
                else (
                    high + low_shift,
                    x.quantile(0.999) + low_shift,
                    x.quantile(0.99) + low_shift,
                    x.quantile(0.97) + low_shift,
                )
            )
            for scale in scales:
                for q in range(10, 138):
                    candidates.append((scale, zero, low_shift, q, zero))
        elif self.kind == "twin-uniform":
            splits = (0.01, 0.03, 0.1, 0.2, 0.35) if self.site == "softmax" else (0.0,)
            for cap in (0.95, 0.99, 0.999, 1.0):
                for split in splits:
                    candidates.append(
                        (x.quantile(cap).clamp_min(EPS), zero, low_shift, one, high * split)
                    )
        elif self.kind == "v2sf":
            signed = self.site == "gelu"
            payload = max(1, 2 ** (self.bits - 1 - int(signed)) - 1)
            default_gap = 2 if signed else 64
            for gap in (default_gap, max(2, default_gap // 2), default_gap * 2):
                for cap in (0.95, 0.99, 0.999, 1.0):
                    peak = x.abs().quantile(cap)
                    candidates.append((peak / (gap * payload), zero, zero, gap, zero))
        elif self.kind == "tanq":
            for a in (1.4, 2.4, 2.8, 3.0):
                center = x.new_tensor(0.5)
                encoded = (a * (x - center)).clamp(-1.56, 1.56).tan()
                scale, offset = self._uniform_candidates(encoded, self.levels)
                for s, z in zip(scale, offset):
                    candidates.append((s, z, center, a, zero))
        elif self.kind == "tulq":
            for eta in (1e-5, 1e-4, 1e-3, 0.01):
                shift = x.new_tensor(eta)
                encoded = -(x + shift).clamp_min(EPS).log2()
                lo, hi = encoded.amin(), encoded.amax()
                for alpha in (0.6, 0.75, 0.9, 1.0):
                    scale = _positive((hi - lo) * alpha / self.levels)
                    for beta in (1.0,) if alpha == 1 else (alpha, (1 + alpha) / 2, 1.0):
                        offset = (-beta * lo / scale).round()
                        candidates.append((scale, offset, shift, one, zero))
        elif self.kind == "hluq":
            shifted = x + low_shift
            for cap in (0.97, 0.99, 0.999, 1.0):
                peak = shifted.quantile(cap).clamp_min(EPS)
                for fraction in (0.05, 0.125, 0.25, 0.5):
                    for log_codes in {max(1, self.levels // 4), (self.levels + 1) // 2, self.levels - 1}:
                        candidates.append((peak, zero, low_shift, log_codes, peak * fraction))
        best = None
        best_error = float("inf")
        # Score grids in chunks to bound memory with large calibration subsets.
        for start in range(0, len(candidates), 32):
            rows = candidates[start : start + 32]
            params = torch.stack(
                [
                    torch.stack([torch.as_tensor(p, device=x.device, dtype=x.dtype) for p in row])
                    for row in rows
                ]
            )
            scale, zp, shift, shape, split = params[:, :, None].unbind(1)
            if self.kind == "adalog":
                if self.site == "softmax":
                    out = torch.stack(
                        [
                            _top_split(x, sc[0], q[0], self.levels, self.top_split, False)
                            for sc, q in zip(scale, shape)
                        ]
                    )
                else:
                    out = _adalog(x, scale, shift, shape, self.levels, False)
            elif self.kind == "twin-uniform":
                split = torch.minimum(split, scale - EPS)
                out = _twin_uniform(x, scale, shift, split, self.levels, False)
            elif self.kind == "v2sf":
                out = _value_two_scale(x, scale, shape, self.levels, self.site == "gelu", False)
            elif self.kind == "tanq":
                out = _tan_grid(x, scale, zp, shape, shift, self.levels, False)
            elif self.kind == "tulq":
                out = _truncated_log(x, scale, zp, shift, self.levels, False)
            else:
                out = _hybrid_grid(x, scale, shift, split, shape, self.levels, False)
            errors = (out - x).square().mean(-1)
            value, index = errors.min(0)
            if value.item() < best_error:
                best_error, best = value.item(), params[index]
        if best is None:
            raise ValueError(f"no finite calibration grid for {self.kind}")
        scale, zero, shift, shape, split = best
        self.scale.fill_(max(scale.item(), EPS))
        self.zero.copy_(zero)
        self.shift.copy_(shift)
        self.shape.copy_(shape)
        self.split.copy_(torch.minimum(split, scale - EPS) if self.kind == "twin-uniform" else split)

    @torch.no_grad()
    def fit(self):
        if not self._samples:
            raise ValueError("a quantized layer received no calibration samples")
        values = torch.cat(self._samples, dim=-1).to(self.scale.device)
        self._samples.clear()
        stride = max(1, math.ceil(values.shape[-1] / 8192))
        values = values[:, ::stride]
        if self.kind == "uniform":
            self._fit_uniform(values)
        else:
            self._fit_special(values[0])


class WeightQuantizer(nn.Module):
    def __init__(self, weight, bits):
        super().__init__()
        self.mode = "raw"
        self.levels = 2**bits - 1
        self.alpha = nn.Parameter(torch.zeros_like(weight), requires_grad=False)
        self.register_buffer("scale", weight.new_ones(weight.shape[0], 1))
        self.register_buffer("zero", weight.new_zeros(weight.shape[0], 1))

    @torch.no_grad()
    def fit(self, weight):
        flat = weight.flatten(1).float()
        upper = flat.amax(1, keepdim=True).clamp_min(0)
        lower = flat.amin(1, keepdim=True).clamp_max(0)
        best = torch.full_like(lower, float("inf"))
        for factor in (1.0, 0.975, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
            scale = _positive((upper - lower) * factor / self.levels)
            zero = (-lower * factor / scale).round().clamp(0, self.levels)
            rounded = _affine_grid(flat, scale, zero, self.levels, False)
            error = (rounded - flat).square().mean(1, keepdim=True)
            improved = error < best
            self.scale.copy_(torch.where(improved, scale, self.scale))
            self.zero.copy_(torch.where(improved, zero, self.zero))
            best = torch.minimum(best, error)
        rest = flat / _positive(self.scale)
        rest = (rest - rest.floor()).clamp(1e-6, 1 - 1e-6)
        self.alpha.copy_(torch.logit((rest - GAMMA) / (ZETA - GAMMA)).reshape_as(weight))

    def targets(self):
        return (self.alpha.sigmoid() * (ZETA - GAMMA) + GAMMA).clamp(0, 1)

    def forward(self, weight):
        if self.mode in ("raw", "calibrate"):
            return weight
        scale = _positive(self.scale)
        offset = self.targets() if self.mode == "soft" else (self.alpha >= 0).to(weight.dtype)
        codes = (weight.flatten(1) / scale).floor() + offset.flatten(1) + self.zero
        return ((codes.clamp(0, self.levels) - self.zero) * scale).reshape_as(weight)


class QuantLinear(nn.Module):
    def __init__(self, linear, weight_bits, act_bits, kind, site, reparam):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.act = ActivationQuantizer(act_bits, kind, site)
        self.weights = WeightQuantizer(self.weight, weight_bits)
        self.register_buffer("channel_ratio", self.weight.new_ones(self.in_features))
        self.register_buffer("channel_shift", self.weight.new_zeros(self.in_features))
        self.reparam = reparam
        self._gather_channel = False
        self._channel_range = None

    @torch.no_grad()
    def _observe_channels(self, x):
        data = x.detach().reshape(-1, self.in_features)
        lo, hi = data.amin(0), data.amax(0)
        if self._channel_range is not None:
            before_lo, before_hi = self._channel_range
            lo, hi = torch.minimum(lo, before_lo), torch.maximum(hi, before_hi)
        self._channel_range = lo, hi

    @torch.no_grad()
    def fit_reparam(self):
        if self._channel_range is None:
            raise ValueError("LayerNorm reparameterization received no calibration samples")
        low, high = self._channel_range
        self._channel_range = None
        low = low.clamp_max(0)
        high = high.clamp_min(0)
        channel_scale = _positive((high - low) / self.act.levels)
        channel_zero = (-low / channel_scale).round().clamp(0, self.act.levels)
        if self.reparam == "mosf":
            shared_scale = channel_scale.median()
            shared_zero = channel_zero.median()
        else:
            shared_scale = channel_scale.mean()
            shared_zero = channel_zero.mean().round()
        self.channel_ratio.copy_((channel_scale / _positive(shared_scale)).clamp(1 / 64, 64))
        self.channel_shift.copy_((channel_zero - shared_zero) * shared_scale)

    def adjusted_weight(self):
        return self.weight * self.channel_ratio if self.reparam != "none" else self.weight

    def forward(self, x):
        mode = self.act.mode
        if mode == "raw":
            return F.linear(x, self.weight, self.bias)
        if self._gather_channel:
            self._observe_channels(x)
        adjusted = x
        if self.reparam != "none":
            adjusted = x / self.channel_ratio + self.channel_shift
        adjusted = self.act(adjusted)
        if mode == "calibrate":
            return F.linear(x, self.weight, self.bias)
        weight = self.adjusted_weight()
        bias = self.bias
        if self.reparam != "none":
            correction = weight @ self.channel_shift
            bias = -correction if bias is None else bias - correction
        return F.linear(adjusted, self.weights(weight), bias)


class QuantConv2d(nn.Module):
    def __init__(self, conv, weight_bits):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        if conv.padding_mode != "zeros":
            raise ValueError("patch projection requires zero padding")
        self.act = ActivationQuantizer(8)
        self.weights = WeightQuantizer(self.weight, weight_bits)

    def adjusted_weight(self):
        return self.weight

    def forward(self, x):
        return F.conv2d(
            self.act(x),
            self.weights(self.weight),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class AttentionOperands(nn.Module):
    def __init__(self, bits, heads, kind):
        super().__init__()
        self.query = ActivationQuantizer(bits, groups=heads)
        self.key = ActivationQuantizer(bits, groups=heads)
        self.value = ActivationQuantizer(bits, groups=heads)
        self.prob = ActivationQuantizer(
            bits,
            kind,
            "softmax",
            groups=heads if kind == "uniform" else 1,
        )
        self.oracle = None
        self.large_threshold = None
        self.reference = None
        self.refinement_samples = None

    @torch.no_grad()
    def collect_refinement(self, attention, values):
        row_count = attention.shape[-2]
        stride = max(1, math.ceil(row_count / 8))
        self.refinement_samples.append(
            (
                attention[:, :, ::stride].detach().float().cpu(),
                values.detach().float().cpu(),
            )
        )

    def forward(self, attention, value):
        value = self.value(value)
        quantized = self.prob(attention)
        if self.refinement_samples is not None:
            self.collect_refinement(attention, value)
        if self.oracle is not None:
            source = attention if self.reference is None else self.reference
            quantized = _oracle(quantized, source, self.oracle, self.large_threshold)
        return quantized @ value


def _attention_forward(self, x, mask=None):
    operands = self.ptq_operands
    window = hasattr(self, "_get_rel_pos_bias")
    if operands.query.mode == "raw" and operands.oracle is None:
        return type(self).forward(self, x, mask=mask) if window else type(self).forward(self, x)
    batch, tokens, channels = x.shape
    qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    if not window:
        q, k = self.q_norm(q), self.k_norm(k)
    q, k = operands.query(q), operands.key(k)
    if window:
        attention = (q * self.scale) @ k.transpose(-2, -1)
        attention = attention + self._get_rel_pos_bias()
        if mask is not None:
            windows = mask.shape[0]
            attention = attention.reshape(-1, windows, self.num_heads, tokens, tokens)
            attention = (attention + mask.unsqueeze(1).unsqueeze(0)).reshape(
                -1,
                self.num_heads,
                tokens,
                tokens,
            )
    else:
        attention = (q @ k.transpose(-2, -1)) * self.scale
    attention = self.attn_drop(attention.softmax(dim=-1))
    out = operands(attention, v).transpose(1, 2).reshape(batch, tokens, channels)
    return self.proj_drop(self.proj(out))


def _is_attention(module):
    return (
        module.__class__.__name__ in ("Attention", "WindowAttention")
        and hasattr(module, "qkv")
        and hasattr(module, "num_heads")
    )


def quantize_model(model, w_bits, a_bits, activation="uniform", reparam=None):
    """Install quantizers in-place with an exact raw-mode fallback."""
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation quantizer {activation}")
    if not 2 <= w_bits <= 8 or not 2 <= a_bits <= 8:
        raise ValueError("supported fake-quantization bit widths are 2 through 8")
    if reparam is None or reparam == "auto":
        reparam = "mean" if w_bits == a_bits else "none"
    if reparam not in {"none", "mean", "mosf"}:
        raise ValueError(f"unknown LayerNorm reparameterization {reparam}")
    modules = list(model.named_modules())
    if any(isinstance(module, QuantLinear) for _, module in modules):
        raise ValueError("model already has quantizers")
    for name, module in modules:
        if _is_attention(module):
            kind = _specialization(activation, "softmax")
            module.ptq_operands = AttentionOperands(a_bits, module.num_heads, kind).to(
                device=module.qkv.weight.device,
                dtype=module.qkv.weight.dtype,
            )
            module.forward = MethodType(_attention_forward, module)
        elif isinstance(module, (nn.Linear, nn.Conv2d)) and name:
            parent_name, _, local_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            if isinstance(module, nn.Conv2d):
                wrapped = QuantConv2d(module, w_bits)
            else:
                site = "gelu" if name.endswith(".mlp.fc2") else "linear"
                kind = _specialization(activation, site) if site == "gelu" else "uniform"
                scale_mode = (
                    reparam
                    if name.endswith((".attn.qkv", ".mlp.fc1", ".downsample.reduction"))
                    else "none"
                )
                wrapped = QuantLinear(module, w_bits, a_bits, kind, site, scale_mode)
            wrapped.to(device=module.weight.device, dtype=module.weight.dtype)
            setattr(parent, local_name, wrapped)
    return model


def _quantizers(module):
    return (
        node for node in module.modules() if isinstance(node, (WeightQuantizer, ActivationQuantizer))
    )


def set_quant_mode(module, mode="hard", drop_prob=0.0):
    if mode not in MODES:
        raise ValueError(f"unknown quantization mode {mode}")
    if not 0 <= drop_prob <= 1:
        raise ValueError("drop_prob must be between 0 and 1")
    for node in _quantizers(module):
        node.mode = mode
        if isinstance(node, ActivationQuantizer):
            node.drop_prob = drop_prob


@contextmanager
def quant_mode(module, mode, drop_prob=0.0):
    previous = [(node, node.mode, getattr(node, "drop_prob", 0.0)) for node in _quantizers(module)]
    set_quant_mode(module, mode, drop_prob)
    try:
        yield
    finally:
        for node, old_mode, old_drop in previous:
            node.mode = old_mode
            if isinstance(node, ActivationQuantizer):
                node.drop_prob = old_drop


def rounding_parameters(module):
    return [node.alpha for node in module.modules() if isinstance(node, WeightQuantizer)]


def activation_parameters(module):
    return [node.scale for node in module.modules() if isinstance(node, ActivationQuantizer)]


def rounding_regularizer(module, exponent):
    rounding = [node.targets() for node in module.modules() if isinstance(node, WeightQuantizer)]
    if not rounding:
        return next(module.parameters()).new_zeros(())
    return sum((1 - (2 * target - 1).abs().pow(exponent)).sum() for target in rounding)


def reconstruction_blocks(model):
    blocks = [("patch_embed", model.patch_embed)]
    if hasattr(model, "layers"):
        for i, layer in enumerate(model.layers):
            if any(isinstance(node, QuantLinear) for node in layer.downsample.modules()):
                blocks.append((f"layers.{i}.downsample", layer.downsample))
            blocks.extend((f"layers.{i}.blocks.{j}", block) for j, block in enumerate(layer.blocks))
        blocks.append(("head.fc", model.head.fc))
    else:
        blocks.extend((f"blocks.{i}", block) for i, block in enumerate(model.blocks))
        blocks.append(("head", model.head))
    return blocks


def _images(batch):
    return batch if isinstance(batch, torch.Tensor) else batch[0]


@torch.no_grad()
def calibrate_model(model, batches, device):
    model.eval()
    model.to(device)
    layers = [node for node in model.modules() if isinstance(node, (QuantLinear, QuantConv2d))]
    adjusted = [node for node in layers if isinstance(node, QuantLinear) and node.reparam != "none"]
    observed = [node for node in _quantizers(model) if isinstance(node, ActivationQuantizer)]
    for node in observed:
        node._samples.clear()
    image_batches = [_images(batch).detach().cpu() for batch in batches]
    if not image_batches:
        raise ValueError("calibration requires at least one image batch")
    with quant_mode(model, "calibrate"):
        for node in adjusted:
            node._gather_channel = True
        try:
            for images in image_batches:
                model(images.to(device))
            for node in adjusted:
                node.fit_reparam()
                node.act._samples.clear()
        finally:
            for node in adjusted:
                node._gather_channel = False
    if adjusted:
        with quant_mode(model, "raw"):
            for node in adjusted:
                node.act.mode = "calibrate"
            for images in image_batches:
                model(images.to(device))
    for node in observed:
        node.fit()
    for layer in layers:
        layer.weights.fit(layer.adjusted_weight())
    set_quant_mode(model, "hard")
    return model


def _oracle(quantized, source, intervention, large_threshold=None):
    if source.shape != quantized.shape:
        raise ValueError("attention oracle source and target shapes differ")
    if intervention == "restore-row-max":
        index = source.argmax(dim=-1, keepdim=True)
        return quantized.scatter(-1, index, source.gather(-1, index))
    if intervention == "restore-l-region":
        if large_threshold is None or not 0 < large_threshold <= 1:
            raise ValueError("Specify an experimental Large threshold in (0, 1].")
        return torch.where(source >= large_threshold, source, quantized)
    if intervention == "remove-row":
        count = max(1, round(source.shape[-1] * 0.01))
        return quantized.scatter(-1, source.topk(count).indices, 0.0)
    flat = quantized.flatten(1)
    raw = source.flatten(1)
    count = max(1, round(flat.shape[-1] * 0.01))
    if intervention == "remove-random":
        index = torch.rand_like(raw).topk(count).indices
    elif intervention == "remove-near-zero":
        index = raw.abs().topk(count, largest=False).indices
    elif intervention in ("remove-near-one", "remove-near-one-normalized"):
        index = (1 - raw).abs().topk(count, largest=False).indices
    else:
        raise ValueError(intervention)
    out = flat.scatter(-1, index, 0.0).reshape_as(quantized)
    if intervention == "remove-near-one-normalized":
        out = out / out.sum(-1, keepdim=True).clamp_min(EPS)
    return out


def _set_reference(operands):
    def record(_module, _inputs, output):
        operands.reference = output.detach()

    return record


@contextmanager
def attention_oracle(model, intervention, reference=None, large_threshold=None):
    """Modify hard attention probabilities after quantization for one evaluation."""
    if intervention not in ORACLES:
        raise ValueError(f"unknown attention intervention {intervention}")
    modules = [(name, node.ptq_operands) for name, node in model.named_modules() if _is_attention(node)]
    if reference is model:
        raise ValueError("provide a separate full-precision oracle model")
    handles = []
    fused = []
    try:
        for name, operands in modules:
            operands.large_threshold = large_threshold
            operands.oracle = intervention
            if reference is not None and intervention.startswith("restore-"):
                source = reference.get_submodule(name)
                fused.append((source, source.fused_attn))
                source.fused_attn = False
                handles.append(source.attn_drop.register_forward_hook(_set_reference(operands)))
        if fused:

            def run_reference(_model, inputs):
                with torch.no_grad(), quant_mode(reference, "raw"):
                    reference(inputs[0])

            handles.append(model.register_forward_pre_hook(run_reference))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for source, original in fused:
            source.fused_attn = original
        for _, operands in modules:
            operands.large_threshold = None
            operands.oracle = None
            operands.reference = None


@torch.no_grad()
def refine_adalog(model, batches, device, fixed=None):
    """Select Top-Split per attention module by calibration output NMSE."""
    sites = [
        node
        for node in model.modules()
        if isinstance(node, AttentionOperands) and node.prob.kind == "adalog"
    ]
    if not sites:
        raise ValueError("AdaLog+ refinement requires calibrated AdaLog attention")
    model.eval()
    for site in sites:
        site.refinement_samples = []
    try:
        with quant_mode(model, "hard"):
            for batch in batches:
                model(_images(batch).to(device))
        for site in sites:
            quantizer = site.prob
            candidates = (0.0, 0.25, 0.5, 0.75) if fixed is None else (fixed,)
            losses = []
            if not site.refinement_samples:
                raise ValueError("No calibration samples for Top-Split")
            for delta in candidates:
                quantizer.top_split.fill_(delta)
                error = 0.0
                for attention, value in site.refinement_samples:
                    attention, value = attention.to(device), value.to(device)
                    target = attention @ value
                    diff = quantizer._quantize(attention, False) @ value - target
                    error += diff.square().sum() / target.square().sum().clamp_min(EPS)
                losses.append(float(error))
            quantizer.top_split.fill_(candidates[losses.index(min(losses))])
    finally:
        for site in sites:
            site.refinement_samples = None
    return model


def _capture_attention_outputs(model, records, used_fused):
    def hook(name):
        def capture(_module, inputs):
            records[name] = inputs[0].detach()

        return capture

    handles = []
    for name, node in model.named_modules():
        if _is_attention(node):
            used_fused.append((node, node.fused_attn))
            node.fused_attn = False
            handles.append(node.proj.register_forward_pre_hook(hook(name)))
    return handles


@torch.no_grad()
def attention_nmse(model, reference, batches, device):
    """Compute per-layer NMSE at the attention matmul output before projection."""
    quantized, full = {}, {}
    used_fused = []
    handles = _capture_attention_outputs(model, quantized, used_fused)
    handles += _capture_attention_outputs(reference, full, used_fused)
    errors, energies = {}, {}
    try:
        with quant_mode(model, "hard"), quant_mode(reference, "raw"):
            for batch in batches:
                images = _images(batch).to(device)
                reference(images)
                model(images)
                for name, value in quantized.items():
                    target = full[name]
                    errors[name] = (
                        errors.get(name, 0.0) + (value.float() - target.float()).square().sum().item()
                    )
                    energies[name] = energies.get(name, 0.0) + target.float().square().sum().item()
    finally:
        for handle in handles:
            handle.remove()
        for node, original in used_fused:
            node.fused_attn = original
    return {name: error / max(energies[name], EPS) for name, error in errors.items()}
