"""Mathematical and end-to-end verification tests for DropMargin.

Run from the repository root:
    python -m pytest tests/test_drop_margin.py -v
"""

import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchmetrics

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ALFM.src.classifiers.linear_classifier import LinearClassifier  # noqa: E402
from ALFM.src.query_strategies.drop_margin import DropMargin  # noqa: E402
from ALFM.src.query_strategies.drop_margin import bonferroni_z0  # noqa: E402
from ALFM.src.query_strategies.drop_margin import compute_drop_margin_eps  # noqa: E402
from ALFM.src.query_strategies.drop_margin import normal_cdf_neg  # noqa: E402
from ALFM.src.query_strategies.drop_margin import normal_cdf_neg_scalar  # noqa: E402
from ALFM.src.query_strategies.registry import QueryType  # noqa: E402


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FakeWrapper:
    """Minimal stand-in for ClassifierWrapper backed by a real LinearClassifier."""

    def __init__(self, classifier: LinearClassifier) -> None:
        self.classifier = classifier
        self.num_classes = classifier.num_classes
        self.trainer_cfg = SimpleNamespace(precision="32")

    def get_probs_and_embedding(self, features: np.ndarray, dropout: bool = False):
        self.classifier.eval()
        self.classifier.set_pred_mode(["probs", "embed"])
        self.classifier.set_dropout(dropout)
        out = self.classifier.predict_step((torch.from_numpy(features), None), 0)
        return out["probs"], out["embed"]


def make_classifier(D: int, C: int, dropout_p: float = 0.75, seed: int = 0) -> LinearClassifier:
    torch.manual_seed(seed)
    metric = torchmetrics.Accuracy(task="multiclass", num_classes=C)
    clf = LinearClassifier(
        D, num_classes=C, dropout_p=dropout_p, lr=1e-2, weight_decay=1e-2, metrics=[metric]
    )
    with torch.no_grad():
        clf.feature_extractor.running_mean.normal_()
        clf.feature_extractor.running_var.uniform_(0.5, 2.0)
    return clf.eval()


# --------------------------------------------------------------------------- #
# 1. Exact algebraic equivalence & Monte Carlo convergence
# --------------------------------------------------------------------------- #
def test_fast_matmul_matches_explicit_pairwise_formula():
    """Two-matmul formulation must match explicit per-(sample, class) L2 norm."""
    torch.manual_seed(0)
    B, D, C = 32, 64, 15
    p = 0.75
    clf = make_classifier(D, C, dropout_p=p, seed=3)
    h = torch.randn(B, D)
    with torch.no_grad():
        z = clf.feature_extractor(h)
        inv_std = torch.rsqrt(clf.feature_extractor.running_var + clf.feature_extractor.eps)
        W = clf.linear.weight.detach()
        b = clf.linear.bias.detach()

    eps_fast = compute_drop_margin_eps(h, z, inv_std, W, b, dropout_p=p)

    # Explicit reference calculation
    logits = F.linear(z, W, b)
    y_hat = logits.argmax(dim=1)
    h_tilde = h * inv_std
    scale = math.sqrt(p / (1.0 - p))
    eps_ref = torch.empty(B)
    for i in range(B):
        yi = int(y_hat[i])
        best = float("inf")
        for c in range(C):
            if c == yi:
                continue
            margin = float((logits[i, yi] - logits[i, c]).clamp(min=0.0))
            denom = scale * float(((W[c] - W[yi]) * h_tilde[i]).norm(p=2)) + 1e-8
            best = min(best, margin / denom)
        eps_ref[i] = best

    torch.testing.assert_close(eps_fast, eps_ref, rtol=1e-4, atol=1e-5)


def test_analytical_variance_and_flip_prob_match_monte_carlo():
    """Analytical eps* and Phi(-eps*) match large-M Monte Carlo Dropout->BN->Linear."""
    torch.manual_seed(42)
    D, C, p = 256, 2, 0.75
    clf = make_classifier(D, C, dropout_p=p, seed=1)
    # Create an image near the boundary so flip probability is non-trivial (~10-40%)
    h = torch.randn(1, D)
    with torch.no_grad():
        z = clf.feature_extractor(h)
        W = clf.linear.weight.detach()
        b = clf.linear.bias.detach()
        # Adjust bias so margin is ~1.0 standard deviation
        inv_std = torch.rsqrt(clf.feature_extractor.running_var + clf.feature_extractor.eps)
        diff_w = W[0] - W[1]
        sigma_analytic = math.sqrt(p / (1.0 - p)) * float((diff_w * (h[0] * inv_std)).norm(p=2))
        logits = F.linear(z, W, b)[0]
        clf.linear.bias[1] = clf.linear.bias[1] + (logits[0] - logits[1]) - 1.0 * sigma_analytic

        eps = compute_drop_margin_eps(h, z, inv_std, clf.linear.weight, clf.linear.bias, dropout_p=p)
        q_analytic = float(normal_cdf_neg(eps)[0])

        # Monte Carlo with M = 40,000 independent pre-BN dropout passes
        M = 40_000
        h_rep = h.expand(M, D)
        h_drop = F.dropout(h_rep, p=p, training=True)
        z_drop = clf.feature_extractor(h_drop)
        logits_drop = clf.linear(z_drop)
        margin_drop = logits_drop[:, 0] - logits_drop[:, 1]

        emp_std = float(margin_drop.std(unbiased=True))
        emp_flip = float((margin_drop < 0).float().mean())

    assert abs(emp_std - sigma_analytic) / sigma_analytic < 0.02
    assert abs(emp_flip - q_analytic) < 0.02


def test_4d_toy_separates_consensus_fragile_conflict():
    """Three images with identical Margins (=2.0) must be ordered: Conflict < Fragile < Consensus."""
    W = torch.tensor([[0.5, 0.5, 0.5, 0.5], [-0.5, -0.5, -0.5, -0.5]], dtype=torch.float32)
    b = torch.zeros(2, dtype=torch.float32)
    inv_std = torch.ones(4, dtype=torch.float32)

    h = torch.tensor(
        [
            [0.5, 0.5, 0.5, 0.5],   # A: consensus (4 features agree) -> eps* = 2.00
            [2.0, 0.0, 0.0, 0.0],   # B: fragile (1 feature only)     -> eps* = 1.00
            [3.0, 3.0, -2.0, -2.0], # C: internal conflict            -> eps* = 2/sqrt(26) ~ 0.392
        ],
        dtype=torch.float32,
    )
    eps = compute_drop_margin_eps(h, h, inv_std, W, b, dropout_p=0.5, delta=0.0)
    torch.testing.assert_close(
        eps,
        torch.tensor([2.0, 1.0, 2.0 / math.sqrt(26.0)], dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    assert eps[2] < eps[1] < eps[0]


# --------------------------------------------------------------------------- #
# 2. Bonferroni schedule & underflow-free top-B floor
# --------------------------------------------------------------------------- #
def test_bonferroni_anchor_and_monotonic_schedule():
    """Verify z_0 = Phi^{-1}(1 - 1/(2C)) and tau_q(t) in (0, 0.5) increasing with s_t."""
    for C in (2, 7, 37, 100, 365):
        z0 = bonferroni_z0(C)
        assert z0 > 0.0
        # C * Phi(-z0) must equal 0.5
        assert abs(C * normal_cdf_neg_scalar(z0) - 0.5) < 1e-6

    rng = np.random.default_rng(0)
    C, D, N = 10, 16, 200
    x = rng.normal(size=(N, D)).astype(np.float32)
    y = np.repeat(np.arange(C, dtype=np.int64), N // C).reshape(-1, 1)
    clf = make_classifier(D, C)
    sampler = DropMargin(features=x, labels=y, init_sampler=None)

    taus_eps, taus_q = [], []
    for n_lab in (10, 40, 100, 150):
        labeled = np.zeros(N, dtype=bool)
        labeled[:n_lab] = True
        sampler.update_state(n_lab // C, labeled, FakeWrapper(clf))
        _, te, tq = sampler._threshold_eps(C)
        taus_eps.append(te)
        taus_q.append(tq)

    assert all(taus_eps[i] > taus_eps[i + 1] > 0 for i in range(len(taus_eps) - 1))
    assert all(0.0 < taus_q[i] < taus_q[i + 1] < 0.5 for i in range(len(taus_q) - 1))

    # Faster alpha=1.0 schedule: tau_eps = z_0 / s_t
    sampler_a1 = DropMargin(alpha=1.0, features=x, labels=y, init_sampler=None)
    labeled = np.zeros(N, dtype=bool)
    labeled[:40] = True  # s_t = 4
    sampler_a1.update_state(4, labeled, FakeWrapper(clf))
    z0_10, te_a1, _ = sampler_a1._threshold_eps(C)
    assert te_a1 == pytest.approx(z0_10 / 4.0)

    with pytest.raises(ValueError, match="alpha"):
        DropMargin(alpha=-0.1, features=x, labels=y, init_sampler=None)


def test_top_b_floor_never_underflows_or_falls_back_to_random():
    """Even when all samples have huge eps* (> 20, where float32 Phi(-eps)==0), pick exact top-B."""
    np.random.seed(0)
    torch.manual_seed(0)
    C, D, N, B = 5, 16, 120, 10
    clf = make_classifier(D, C, dropout_p=0.5, seed=5)
    # Push classifier weights huge so eps* >> 20 everywhere (below tau_eps -> floor triggered)
    with torch.no_grad():
        clf.linear.bias.zero_()
        clf.feature_extractor.running_mean.zero_()
        clf.feature_extractor.running_var.fill_(1.0)
        # Scale up bias separation so margins are massive compared to dropout std
        clf.linear.weight.mul_(0.01)
        clf.linear.bias[0] = 100.0

    rng = np.random.default_rng(0)
    x = rng.normal(size=(N, D)).astype(np.float32)
    y = rng.integers(C, size=(N, 1)).astype(np.int64)
    labeled = np.zeros(N, dtype=bool)
    labeled[:50] = True  # s_t = 10 -> tight tau_eps

    sampler = DropMargin(features=x, labels=y, init_sampler=None)
    sampler.update_state(10, labeled, FakeWrapper(clf))

    mask = sampler.query(B)
    assert mask.dtype == bool
    assert mask.sum() == B
    assert not (mask & labeled).any()
    assert sampler.meta_data["used_top_b_floor"] is True
    assert sampler.meta_data["num_candidates"] == B


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_selection_invariants_and_reproducibility(beta: float):
    """Exact B unique unlabeled points, reproducible, works both unweighted and weighted."""
    D, C, N, B = 24, 6, 300, 12
    rng = np.random.default_rng(7)
    x = rng.normal(size=(N, D)).astype(np.float32)
    y = rng.integers(C, size=(N, 1)).astype(np.int64)
    labeled = np.zeros(N, dtype=bool)
    labeled[:18] = True
    clf = make_classifier(D, C, dropout_p=0.75, seed=2)

    masks = []
    for _ in range(2):
        np.random.seed(123)
        torch.manual_seed(123)
        sampler = DropMargin(
            kmeans_weight_beta=beta, batch_size=64, features=x, labels=y, init_sampler=None
        )
        sampler.update_state(1, labeled.copy(), FakeWrapper(clf))
        mask = sampler.query(B)
        assert mask.sum() == B
        assert not (mask & labeled).any()
        assert sampler.meta_data["dropout_p"] == pytest.approx(0.75)
        masks.append(mask)

    assert np.array_equal(masks[0], masks[1])


def test_registry_contains_drop_margin():
    assert QueryType["drop_margin"].value is DropMargin


# --------------------------------------------------------------------------- #
# 3. End-to-end AL loop through Hydra + Lightning (no Stage 0 cache needed!)
# --------------------------------------------------------------------------- #
def test_end_to_end_drop_margin_al_loop():
    from hydra import compose
    from hydra import initialize_config_dir

    from ALFM.src.run.al_train import al_train

    D, C, n_train, n_test = 64, 10, 400, 100
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(C, D)).astype(np.float32) * 0.8

    def split(n):
        y = rng.integers(C, size=n)
        return (centers[y] + rng.normal(size=(n, D))).astype(np.float32), y.reshape(-1, 1)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        (tmp / "cifar10").mkdir(parents=True, exist_ok=True)
        vector_file = str(tmp / "cifar10" / "dino_vit_S14.hdf")
        train_x, train_y = split(n_train)
        test_x, test_y = split(n_test)

        with h5py.File(vector_file, "w") as fh:
            fh.create_dataset("train/features", data=train_x)
            fh.create_dataset("train/labels", data=train_y)
            fh.create_dataset("test/features", data=test_x)
            fh.create_dataset("test/labels", data=test_y)

        overrides = [
            "query_strategy=drop_margin",
            "model=dino_vit_S14",
            f"model.num_features={D}",
            "dataset=cifar10",
            "iterations.n=3",
            "budget.init=2",
            "budget.step=2",
            "seed=1",
            "trainer.max_epochs=25",
            "trainer.precision=16-mixed" if DEVICE == "cuda" else "trainer.precision=32",
            f"trainer.default_root_dir={(tmp / 'ckpt').as_posix()}",
            "dataloader.num_workers=0",
            "force_exp=true",
        ]

        with initialize_config_dir(str(REPO_ROOT / "ALFM" / "conf"), version_base="1.1"):
            cfg = compose("al_train.yaml", overrides=overrides)

        assert cfg.init_strategy.name == "random_init"
        assert cfg.query_strategy.name == "drop_margin"
        al_train(vector_file, str(tmp / "logs"), cfg)

        csv_dir = tmp / "logs" / "results" / "cifar10" / "dino_vit_S14"
        results = [p for p in csv_dir.glob("*.csv") if not p.name.endswith("_query.csv")]
        assert len(results) == 1
        rows = results[0].read_text().strip().splitlines()
        assert len(rows) == 1 + 3  # header + 3 AL rounds

        diag = next(csv_dir.glob("*_query.csv")).read_text().strip().splitlines()
        assert len(diag) == 1 + 2  # header + 2 queries
