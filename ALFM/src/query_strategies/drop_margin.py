"""DropMargin: Closed-Loop Standard-Error-Scaled Disagreement Active Learning.

Self-contained, zero-hyperparameter, 100% black-box active learning strategy built
directly on the standard ALFM linear head ``Dropout(p) -> BatchNorm1d -> Linear(W, b)``:

1. **Exact Analytical Dropout-Margin Z-Score (2-Matmul Formulation):**
   For every unlabeled sample ``u`` with frozen encoder embedding ``h_u`` and
   eval-mode BatchNorm output ``z_u = (h_u - mu) / s``, inverted feature dropout
   with rate ``p`` applied before BatchNorm induces zero-mean perturbation
   ``Delta_{u,j} = (M_j / (1 - p) - 1) * h_{u,j} / s_j`` with exact diagonal
   variance ``(p / (1 - p)) * (h_{u,j} / s_j)^2``.
   For each rival class ``c != y_hat``, the logit-margin signal-to-noise ratio is:

       ``eps*(u, c) = m_c(z_u) / (sqrt(p / (1 - p)) * ||(w_c - w_{y_hat}) * (h_u / s)||_2 + delta)``
       ``eps*(u)    = min_{c != y_hat} eps*(u, c)``

   and the Gaussian CLT flip probability is ``q_u = Phi(-eps*(u)) in (0, 0.5]``.

2. **Unified Disagreement Rate x Standard-Error Ratio (0 Hyperparameters):**
   Computes the target candidate pool size ``M_t in [B, |U_t|]`` via:

       ``eta_t = 1.0 if |D_l^(t)| == 0 else min(1.0, sqrt(B / |D_l^(t)|))``,
       ``M_t   = ceil(B + rho_t * eta_t * (|U_t| - B))``,

   where ``rho_t in [0, 1]`` estimates the disagreement-region probability mass:
   - At round ``t = 1`` (no ``f_0`` yet): intra-round Bonferroni disagreement
     ``rho_1 = mean(eps_1*(u) <= z_0)`` with ``z_0 = Phi^{-1}(1 - 1 / (2C))``
     (or ``1.0`` on cold start ``|D_l| == 0``).
   - At rounds ``t >= 2``: inter-round empirical prediction churn
     ``rho_t = mean(y_hat_u^(t) != y_hat_u^(t-1))`` between consecutive eval
     models ``f_{t-1}`` and ``f_t``.

3. **Diverse Batch Selection (or Top-B Ablation):**
   - Default (``topk=False``): selects ``B`` unique representatives from the
     Top-``M_t`` lowest-``eps*(u)`` candidates via unweighted Unique-Nearest
     Faiss K-Means on L2-normalized ``z_u`` (skipping K-Means when ``M_t == B``).
   - Ablation (``topk=True``): pure uncertainty selection taking the exact ``B``
     samples with smallest ``eps*(u)`` (no K-Means).
"""

import logging
import math
import time
from typing import Any
from typing import Dict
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
_CHUNK_SIZE = 4096


def bonferroni_z0(num_classes: int) -> float:
    """Compute parameter-free Bonferroni anchor ``z_0 = Phi^{-1}(1 - 1 / (2C))``."""
    c = max(2, int(num_classes))
    val = torch.special.erfinv(torch.tensor(1.0 - 1.0 / c, dtype=torch.float64))
    return float(_SQRT2 * val.item())


def normal_cdf_neg(x: torch.Tensor) -> torch.Tensor:
    """Gaussian survival / flip probability ``Phi(-x) = 0.5 * erfc(x / sqrt(2))``."""
    return 0.5 * torch.erfc(x / _SQRT2)


def _batchnorm_inv_scale(
    feature_extractor: nn.Module, dim: int, device: torch.device
) -> torch.Tensor:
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


def compute_sqrt_leverage(budget: int, num_labeled: int) -> float:
    """Compute dimensionless standard-error ratio ``eta_t = min(1, sqrt(B / |D_l|))``."""
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")
    if num_labeled <= 0:
        return 1.0
    return min(1.0, math.sqrt(float(budget) / float(num_labeled)))


def compute_pool_size(
    num_unlabeled: int,
    budget: int,
    num_labeled: int,
    disagreement_rate: float,
    topk: bool = False,
) -> int:
    """Compute DropMargin target candidate pool size ``M_t in [B, |U_t|]``.

    When ``topk=True``, returns ``min(budget, num_unlabeled)`` (pure Top-B ablation).
    Otherwise uses:
        ``M_t = ceil(B + rho_t * min(1, sqrt(B / |D_l|)) * (|U_t| - B))``
    with cold-start ``|D_l| == 0`` returning ``|U_t|``.
    """
    if num_unlabeled <= 0 or budget <= 0:
        raise ValueError(
            f"num_unlabeled ({num_unlabeled}) and budget ({budget}) must be positive"
        )
    if topk:
        return min(int(budget), int(num_unlabeled))
    if budget >= num_unlabeled or num_labeled <= 0:
        return int(num_unlabeled)

    rho = min(1.0, max(0.0, float(disagreement_rate)))
    eta = compute_sqrt_leverage(budget, num_labeled)
    raw_m = float(budget) + rho * eta * float(num_unlabeled - budget)
    return max(int(budget), min(int(num_unlabeled), int(math.ceil(raw_m))))


class DropMargin(BaseQuery):
    """Zero-hyperparameter Closed-Loop Standard-Error-Scaled DropMargin query strategy."""

    def __init__(self, topk: bool = False, **params: Any) -> None:
        """Create the DropMargin sampler.

        Args:
            topk: if ``True``, run pure Top-B uncertainty ablation (skip K-Means).
        """
        super().__init__(**params)
        self.topk = bool(topk)
        self.num_classes = max(2, int(len(np.unique(self.labels))))
        self._prev_preds: Optional[NDArray[np.int64]] = None

    def _classifier_dropout_p(self) -> float:
        classifier = getattr(self.model, "classifier", None)
        drop_mod = getattr(classifier, "dropout", None)
        p = float(getattr(drop_mod, "p", 0.75))
        if not 0.0 < p < 1.0:
            raise ValueError(
                f"Classifier dropout.p must be in (0, 1) for DropMargin, got {p}."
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

    def meta_dict(self) -> Dict[str, Any]:
        return {
            "iteration": None,
            "topk": None,
            "num_labeled": None,
            "disagreement_rate": None,
            "sqrt_leverage": None,
            "effective_ratio": None,
            "num_unlabeled": None,
            "budget": None,
            "num_candidates": None,
            "candidate_ratio": None,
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
        """Compute exact analytical ``eps*(u)`` across all unlabeled samples in GPU chunks."""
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

        for start in range(0, n, _CHUNK_SIZE):
            end = start + _CHUNK_SIZE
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
        # Loads best checkpoint into self.model.classifier and returns eval-mode probs & BN embeddings z_u
        probs, z_u = self.model.get_probs_and_embedding(raw_unlabeled, dropout=False)

        dropout_p = self._classifier_dropout_p()
        num_classes = self._resolve_num_classes()
        num_labeled = int(np.count_nonzero(self.labeled_pool))
        eps_star = self._compute_all_eps_star(raw_unlabeled, z_u, dropout_p)

        # Unified disagreement rate rho_t:
        # - Round 1 (no f_0): intra-round Bonferroni disagreement mean(eps*(u) <= z_0)
        # - Rounds t >= 2: inter-round empirical prediction churn mean(y^(t) != y^(t-1))
        curr_preds = probs.argmax(dim=1).detach().cpu().numpy().astype(np.int64)
        if self._prev_preds is None:
            if num_labeled <= 0:
                disagreement_rate = 1.0
            else:
                z0 = bonferroni_z0(num_classes)
                disagreement_rate = float((eps_star <= z0).float().mean().item())
        else:
            prev_on_u = self._prev_preds[unlabeled_indices]
            valid = prev_on_u >= 0
            disagreement_rate = (
                float(np.mean(curr_preds[valid] != prev_on_u[valid]))
                if np.any(valid)
                else 1.0
            )
        next_prev = np.full(len(self.features), -1, dtype=np.int64)
        next_prev[unlabeled_indices] = curr_preds
        self._prev_preds = next_prev

        sqrt_leverage = compute_sqrt_leverage(num_samples, num_labeled)
        target_pool_size = compute_pool_size(
            num_unlabeled=num_unlabeled,
            budget=num_samples,
            num_labeled=num_labeled,
            disagreement_rate=disagreement_rate,
            topk=self.topk,
        )

        if target_pool_size >= num_unlabeled:
            candidates = torch.arange(num_unlabeled, dtype=torch.int64)
        else:
            _, top_pos = torch.topk(eps_star, k=target_pool_size, largest=False)
            candidates, _ = torch.sort(top_pos)

        num_candidates = len(candidates)
        cand_eps = eps_star[candidates]
        cand_q = normal_cdf_neg(cand_eps)

        # Diverse selection via unweighted Unique-Nearest Faiss K-Means (skipped when M_t == B / topk=True)
        if num_candidates == num_samples:
            chosen = candidates
        else:
            candidate_vectors = F.normalize(z_u[candidates], dim=1).numpy()
            selected = select_unique_nearest_to_centroids(candidate_vectors, num_samples)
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
        effective_ratio = 0.0 if self.topk else disagreement_rate * sqrt_leverage

        self.meta_data = {
            "iteration": int(self.iteration),
            "topk": bool(self.topk),
            "num_labeled": int(num_labeled),
            "disagreement_rate": float(disagreement_rate),
            "sqrt_leverage": float(sqrt_leverage),
            "effective_ratio": float(effective_ratio),
            "num_unlabeled": int(num_unlabeled),
            "budget": int(num_samples),
            "num_candidates": int(num_candidates),
            "candidate_ratio": num_candidates / num_unlabeled,
            "mean_cand_eps": mean_cand_eps,
            "mean_cand_q": mean_cand_q,
            "query_time_s": elapsed,
        }

        mode_tag = "topk" if self.topk else "default"
        logging.info(
            f"drop_margin({mode_tag}) [iter {self.iteration}] rho={disagreement_rate:.4f}, "
            + f"sqrt_eta={sqrt_leverage:.4f} (eff={effective_ratio:.4f}), "
            + f"|I|={num_candidates} ({num_candidates / num_unlabeled:.4f}), "
            + f"B={num_samples}, mean_q={mean_cand_q:.4f}, query time={elapsed:.2f}s"
        )
        return mask
