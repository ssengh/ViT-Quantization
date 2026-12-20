"""Normalized curvature, bounded first-order correction and gate statistics."""

import numpy as np
import torch


def _components(error, diagonal, rank_vector):
    flat_error = error.flatten(1)
    diagonal_term = (flat_error.square() * diagonal).sum(dim=-1)
    rank_term = (flat_error.abs() @ rank_vector).square()
    return torch.stack((diagonal_term, rank_term))


def quadratic_score(components, initial, alpha):
    normalized = components / initial.reshape(2, 1)
    return 2 * ((1 - alpha) * normalized[0] + alpha * normalized[1])


def pcfo_correction(quadratic, signed, kappa, beta, lam, epsilon=1e-8):
    bound = quadratic.detach()
    return beta * bound * torch.tanh(lam * kappa * signed / (bound + epsilon))


def spearman(left, right):
    """Compute rank correlation with average ranks for ties."""
    if len(left) != len(right) or len(left) < 2:
        return None

    def rank(values):
        _, inverse, counts = np.unique(np.asarray(values), return_inverse=True, return_counts=True)
        average = counts.cumsum() - (counts - 1) / 2
        ranks = average[inverse]
        return ranks - ranks.mean()

    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    x, y = rank(left), rank(right)
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm == 0:
        return None
    return float(np.clip(np.dot(x, y) / norm, -1, 1))


def gate_passed(median, wins, total):
    return total > 0 and median is not None and median >= 0.05 and wins / total >= 0.70
