"""DropMargin active learning query strategy.

Analytical, black-box, zero-hyperparameter active learning built directly on top of
the standard ALFM linear head ``Dropout(p) -> BatchNorm1d -> Linear(W, b)``:

1. **Exact Analytical Dropout-Margin Z-Score (M -> inf limit of DropQuery):**
   For every unlabeled sample ``u`` with frozen encoder embedding ``h_u`` and
   eval-mode BatchNorm output ``z_u = (h_u - mu) / s``, inverted feature dropout
   with rate ``p`` applied before BatchNorm induces zero-mean perturbation
   ``Delta_{u,j} = (M_j / (1 - p) - 1) * h_{u,j} / s_j`` with exact diagonal
   variance ``(p / (1 - p)) * (h_{u,j} / s_j)^2``.
   For each rival class ``c != y_hat``, the logit-margin signal-to-noise ratio is:

       ``eps*(u, c) = m_c(z_u) / (sqrt(p / (1 - p)) * ||(w_c - w_{y_hat}) * (h_u / s)||_2 + delta)``
       ``eps*(u)    = min_{c != y_hat} eps*(u, c)``

   and the Gaussian CLT flip probability is ``q_u = Phi(-eps*(u)) in (0, 0.5]``.

2. **Bonferroni + O(1 / sqrt(s_t)) Adaptive Threshold:**
   With ``C`` classes and ``s_t = |D_l| / C`` labeled samples per class, the
   multi-class union bound ``C * Phi(-z_0) = 0.5`` yields the parameter-free anchor

       ``z_0 = Phi^{-1}(1 - 1 / (2C)) = sqrt(2) * erfinv(1 - 1 / C)``,
       ``tau_eps(t) = z_0 / sqrt(s_t)``  (equivalently ``tau_q(t) = Phi(-tau_eps(t))``).

   Filtering and ranking operate directly on ``eps*(u) <= tau_eps(t)`` to avoid
   float32 underflow in ``Phi(-eps)`` at large ``eps``. If fewer than ``B``
   samples satisfy the threshold, the ``B`` unlabeled samples with smallest
   ``eps*(u)`` are taken (continuous top-B floor; never random fallback).

3. **Diverse Batch Selection:**
   Select ``B`` unique representatives from the candidate pool via Faiss K-Means
   (``select_unique_nearest_to_centroids``) on L2-normalized ``z_u``, optionally
   weighted by ``q_u ** kmeans_weight_beta`` when ``kmeans_weight_beta > 0``.
"""

import logging
import math
import time
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from ALFM.src.clustering.kmeans import select_unique_nearest_to_centroids
from ALFM.src.query_strategies.base_query import BaseQuery


DELTA = 1e-8
_SQRT2 = math.sqrt(2.0)


def bonferroni_z0(num_classes: int) -> float:
    """Compute parameter-free Bonferroni anchor ``z_0 = Phi^{-1}(1 - 1 / (2C))``."""
    c = max(2, int(num_classes))
    val = torch.special.erfinv(torch.tensor(1.0 - 1.0 / c, dtype=torch.float64))
    return float(_SQRT2 * val.item())


def normal_cdf_neg(x: torch.Tensor) -> torch.Tensor:
    """Gaussian survival / flip probability ``Phi(-x) = 0.5 * erfc(x / sqrt(2))``."""
    return 0.5 * torch.erfc(x / _SQRT2)


def normal_cdf_neg_scalar(x: float) -> float:
    """Scalar version of ``Phi(-x)``."""
    if math.isinf(x):
        return 0.0 if x > 0 else 1.0
    return 0.5 * math.erfc(x / _SQRT2)


def _batchnorm_inv_scale(feature_extractor: nn.Module, dim: int, device: torch.device) -> torch.Tensor:
    """Return coordinate-wise scaling ``|gamma_j| / sqrt(running_var_j + eps)`` of BatchNorm1d."""
    if not isinstance(feature_extractor, nn.BatchNorm1d):
        raise TypeError(
            "DropMargin requires a BatchNorm1d feature_extractor (LinearClassifier); "
            f"got {type(feature_extractor).__name__}"
        )
    if feature_extractor.running_var is None:
        return torch.ones(dim, dtype=torch.float32, device=device)

    inv_std = torch.rsqrt(
        feature_extractor.running_var.detach().to(device=device, dtype=torch.float32)
        + float(feature_extractor.eps)
    )
    if feature_extractor.affine and feature_extractor.weight is not None:
        inv_std = inv_std * feature_extractor.weight.detach().to(
            device=device, dtype=torch.float32
        ).abs()
    return inv_std


@torch.no_grad()
def compute_drop_margin_eps(
    h: torch.Tensor,
    z: torch.Tensor,
    inv_std: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    dropout_p: float,
    delta: float = DELTA,
) -> torch.Tensor:
    """Compute exact analytical dropout-margin Z-score ``eps*(u)`` for a batch.

    Uses the algebraic identity
        ``||(w_c - w_{y_hat}) * h_tilde||_2^2 = (h_sq @ W_sq^T)_c + (h_sq @ W_sq^T)_{y_hat} - 2 ((h_sq * w_{y_hat}) @ W^T)_c``
    requiring only two ``(B, D) @ (D, C)`` matrix multiplications instead of
    materializing a ``(B, C, D)`` tensor.

    Args:
        h: raw frozen encoder features, shape ``(B, D)``.
        z: eval-mode BatchNorm features ``BN(h)``, shape ``(B, D)``.
        inv_std: BatchNorm inverse scale ``1 / sqrt(var + eps)``, shape ``(D,)``.
        weight: linear classifier weight matrix ``W``, shape ``(C, D)``.
        bias: optional linear classifier bias ``b``, shape ``(C,)``.
        dropout_p: pre-BatchNorm dropout probability ``p in (0, 1)``.
        delta: numerical guard added to the denominator.

    Returns:
        ``eps_star`` of shape ``(B,)`` (non-negative float32 tensor).
    """
    if not 0.0 < dropout_p < 1.0:
        raise ValueError(f"dropout_p must be in (0, 1), got {dropout_p}")

    h_f = h.float()
    z_f = z.float()
    w_f = weight.float()
    b_f = bias.float() if bias is not None else None

    logits = F.linear(z_f, w_f, b_f)  # (B, C)
    y_hat = logits.argmax(dim=1)  # (B,)
    top_logit = logits.gather(1, y_hat.unsqueeze(1))  # (B, 1)
    margins = (top_logit - logits).clamp(min=0.0)  # (B, C)

    h_tilde_sq = (h_f * inv_std.float()).square()  # (B, D)
    w_sq = w_f.square()  # (C, D)

    term_c = h_tilde_sq @ w_sq.t()  # (B, C)
    term_yhat = term_c.gather(1, y_hat.unsqueeze(1))  # (B, 1)
    w_yhat = w_f[y_hat]  # (B, D)
    cross = (h_tilde_sq * w_yhat) @ w_f.t()  # (B, C)

    diff_var = (term_c + term_yhat - 2.0 * cross).clamp(min=0.0)
    var_scale = dropout_p / (1.0 - dropout_p)
    std = torch.sqrt(var_scale * diff_var)

    eps_all = margins / (std + delta)
    eps_all.scatter_(1, y_hat.unsqueeze(1), float("inf"))
    return eps_all.min(dim=1).values


class DropMargin(BaseQuery):
    """Parameter-free analytical Dropout-Margin active learning query strategy."""

    def __init__(
        self,
        dropout_p: Optional[float] = None,
        alpha: float = 0.5,
        kmeans_weight_beta: float = 0.0,
        batch_size: int = 4096,
        **params: Any,
    ) -> None:
        """Create the DropMargin sampler.

        Args:
            dropout_p: pre-BatchNorm dropout probability ``p``. If ``None`` (default),
                reads ``self.model.classifier.dropout.p`` automatically so no query
                hyperparameter needs to be tuned.
            alpha: decay exponent in ``tau_eps(t) = z_0 / (s_t ** alpha)`` (``alpha >= 0``,
                default ``0.5``). Higher values shrink the candidate pool faster as
                labeled samples per class ``s_t`` grow.
            kmeans_weight_beta: optional exponent ``beta >= 0`` for weighting K-Means
                candidates by ``q_u ** beta`` (``0.0`` = unweighted K-Means).
            batch_size: unlabeled samples per vectorized GPU chunk.
        """
        super().__init__(**params)
        if dropout_p is not None and not 0.0 < float(dropout_p) < 1.0:
            raise ValueError(f"dropout_p must be in (0, 1) or None, got {dropout_p}")
        if float(alpha) < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if float(kmeans_weight_beta) < 0.0:
            raise ValueError(
                f"kmeans_weight_beta must be >= 0, got {kmeans_weight_beta}"
            )

        self.dropout_p: Optional[float] = None if dropout_p is None else float(dropout_p)
        self.alpha = float(alpha)
        self.kmeans_weight_beta = float(kmeans_weight_beta)
        self.batch_size = int(batch_size)
        self.num_classes = max(2, int(len(np.unique(self.labels))))
        self.history: List[Dict[str, Any]] = []

    def _resolve_dropout_p(self) -> float:
        if self.dropout_p is not None:
            return self.dropout_p
        classifier = getattr(self.model, "classifier", None)
        drop_mod = getattr(classifier, "dropout", None)
        p = float(getattr(drop_mod, "p", 0.75))
        if not 0.0 < p < 1.0:
            raise ValueError(
                f"Classifier dropout.p must be in (0, 1) for DropMargin, got {p}. "
                "Specify query_strategy.params.dropout_p explicitly if training with dropout_p=0."
            )
        return p

    def _resolve_num_classes(self) -> int:
        model_c = getattr(self.model, "num_classes", None)
        if model_c is not None and int(model_c) >= 2:
            return int(model_c)
        classifier = getattr(self.model, "classifier", None)
        clf_c = getattr(classifier, "num_classes", None)
        if clf_c is not None and int(clf_c) >= 2:
            return int(clf_c)
        return self.num_classes

    def _threshold_eps(self, num_classes: int) -> tuple[float, float, float]:
        """Return ``(z_0, tau_eps, tau_q)`` from Bonferroni + O(1 / s_t^alpha) schedule."""
        z0 = bonferroni_z0(num_classes)
        samples_per_class = float(np.count_nonzero(self.labeled_pool)) / num_classes
        if samples_per_class <= 0.0:
            return z0, float("inf"), 0.0
        tau_eps = z0 / (samples_per_class ** self.alpha)
        tau_q = normal_cdf_neg_scalar(tau_eps)
        return z0, tau_eps, tau_q

    def meta_dict(self) -> Dict[str, Any]:
        return {
            "iteration": None,
            "alpha": None,
            "z0": None,
            "tau_eps": None,
            "tau_q": None,
            "dropout_p": None,
            "num_unlabeled": None,
            "budget": None,
            "num_candidates": None,
            "candidate_ratio": None,
            "used_top_b_floor": None,
            "mean_cand_eps": None,
            "mean_cand_q": None,
            "query_time_s": None,
        }

    @torch.no_grad()
    def _compute_all_eps_star(
        self,
        raw_features: NDArray[np.float32],
        z_u: torch.Tensor,
        dropout_p: float,
    ) -> torch.Tensor:
        """Compute exact ``eps*(u)`` across all unlabeled samples in GPU chunks."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        classifier = self.model.classifier
        feature_extractor, linear = classifier.feature_extractor, classifier.linear

        inv_std = _batchnorm_inv_scale(feature_extractor, raw_features.shape[1], device)
        weight = linear.weight.detach().to(device=device, dtype=torch.float32)
        bias = (
            linear.bias.detach().to(device=device, dtype=torch.float32)
            if linear.bias is not None
            else None
        )

        n = len(raw_features)
        eps_star = torch.empty((n,), dtype=torch.float32)

        for start in range(0, n, self.batch_size):
            end = start + self.batch_size
            h_chunk = torch.from_numpy(
                np.ascontiguousarray(raw_features[start:end], dtype=np.float32)
            ).to(device)
            z_chunk = z_u[start:end].to(device=device, dtype=torch.float32)
            eps_star[start:end] = compute_drop_margin_eps(
                h_chunk, z_chunk, inv_std, weight, bias, dropout_p
            ).cpu()

        return eps_star

    def query(self, num_samples: int) -> NDArray[np.bool_]:
        """Select ``num_samples`` unlabeled datapoints to label next."""
        start_time = time.perf_counter()
        self.meta_data = self.meta_dict()
        unlabeled_indices = np.flatnonzero(~self.labeled_pool)
        num_unlabeled = len(unlabeled_indices)

        if num_samples > num_unlabeled:
            raise ValueError(
                f"num_samples ({num_samples}) is greater than unlabeled pool size ({num_unlabeled})"
            )

        raw_unlabeled = self.features[unlabeled_indices]
        # Loads best checkpoint into self.model.classifier and returns eval-mode BN embeddings z_u
        _, z_u = self.model.get_probs_and_embedding(raw_unlabeled, dropout=False)

        dropout_p = self._resolve_dropout_p()
        num_classes = self._resolve_num_classes()
        z0, tau_eps, tau_q = self._threshold_eps(num_classes)

        eps_star = self._compute_all_eps_star(raw_unlabeled, z_u, dropout_p)

        # Filter directly on eps*(u) <= tau_eps(t) to avoid float32 CDF underflow
        candidates = torch.nonzero(eps_star <= tau_eps, as_tuple=False).flatten()
        used_top_b_floor = False
        if len(candidates) < num_samples:
            used_top_b_floor = True
            _, top_pos = torch.topk(eps_star, k=num_samples, largest=False)
            candidates, _ = torch.sort(top_pos)

        num_candidates = len(candidates)
        cand_eps = eps_star[candidates]
        cand_q = normal_cdf_neg(cand_eps)

        # Diverse selection via Unique-Nearest Faiss K-Means on L2-normalized z_u
        candidate_vectors = F.normalize(z_u[candidates]).numpy()
        weights: Optional[NDArray[np.float32]] = None
        if self.kmeans_weight_beta > 0.0 and num_candidates > num_samples:
            weights = (cand_q ** self.kmeans_weight_beta).numpy().astype(np.float32)

        selected = select_unique_nearest_to_centroids(
            candidate_vectors, num_samples, weights=weights
        )
        chosen = candidates[selected]

        mask = np.zeros(len(self.features), dtype=bool)
        mask[unlabeled_indices[chosen.numpy()]] = True

        if mask.sum() != num_samples or (mask & self.labeled_pool).any():
            raise RuntimeError(
                "drop_margin selection violated uniqueness / pool invariants"
            )

        elapsed = time.perf_counter() - start_time
        mean_cand_eps = float(cand_eps.mean().item()) if num_candidates > 0 else float("nan")
        mean_cand_q = float(cand_q.mean().item()) if num_candidates > 0 else float("nan")

        self.meta_data = {
            "iteration": int(self.iteration),
            "alpha": float(self.alpha),
            "z0": float(z0),
            "tau_eps": float(tau_eps),
            "tau_q": float(tau_q),
            "dropout_p": float(dropout_p),
            "num_unlabeled": int(num_unlabeled),
            "budget": int(num_samples),
            "num_candidates": int(num_candidates),
            "candidate_ratio": num_candidates / num_unlabeled,
            "used_top_b_floor": bool(used_top_b_floor),
            "mean_cand_eps": mean_cand_eps,
            "mean_cand_q": mean_cand_q,
            "query_time_s": elapsed,
        }
        self.history.append(dict(self.meta_data))

        logging.info(
            f"drop_margin [iter {self.iteration}] alpha={self.alpha:g}, tau_eps={tau_eps:.4f} (tau_q={tau_q:.4f}), "
            + f"|I|={num_candidates} ({num_candidates / num_unlabeled:.4f}), B={num_samples}, "
            + f"floor={used_top_b_floor}, mean_q={mean_cand_q:.4f}, query time={elapsed:.2f}s"
        )
        return mask
