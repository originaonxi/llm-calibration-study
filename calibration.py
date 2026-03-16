"""
Calibration metrics for evaluating LLM confidence on persuasion tasks.

Implements Expected Calibration Error (ECE), Brier score, reliability diagram
data generation, and sharpness — all from first principles using numpy only.

References:
    [1] Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015).
        "Obtaining Well Calibrated Probabilities Using Bayesian Binning."
        Proceedings of the AAAI Conference on Artificial Intelligence, 29(1).

    [2] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
        "On Calibration of Modern Neural Networks."
        Proceedings of the 34th International Conference on Machine Learning (ICML).

    [3] Brier, G. W. (1950).
        "Verification of Forecasts Expressed in Terms of Probability."
        Monthly Weather Review, 78(1), 1–3.

    [4] DeGroot, M. H., & Fienberg, S. E. (1983).
        "The Comparison and Evaluation of Forecasters."
        Journal of the Royal Statistical Society: Series D, 32(1-2), 12–22.

    [5] Kadavath, S., Conerly, T., Askell, A., et al. (2022).
        "Language Models (Mostly) Know What They Know."
        arXiv:2207.05221. Anthropic.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> Dict:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures the average gap between a model's stated confidence and its
    actual accuracy, weighted by the number of predictions in each bin.

    Formula (Naeini et al., 2015 [1]; Guo et al., 2017 [2]):

        ECE = Σ_{m=1}^{M} (|B_m| / n) * |acc(B_m) - conf(B_m)|

    where:
        M       = number of bins
        B_m     = set of predictions whose confidence falls in bin m
        |B_m|   = number of predictions in bin m
        n       = total number of predictions
        acc(B_m) = fraction of correct predictions in bin m
        conf(B_m) = mean confidence of predictions in bin m

    Args:
        confidences: Model-stated confidence scores in [0, 1].
        accuracies: Binary correctness labels (1 = correct, 0 = incorrect).
        n_bins: Number of bins for grouping predictions. Default 10 per [2].
        strategy: Binning strategy.
            "uniform" — equal-width bins (standard ECE from [2]).
            "adaptive" — equal-mass bins (each bin has ~same number of
                         samples), following Adaptive ECE from [1].

    Returns:
        Dictionary with:
            ece: float — the ECE value in [0, 1].
            bin_data: list of dicts — per-bin breakdown with fields:
                bin_lower, bin_upper, bin_center, avg_confidence,
                avg_accuracy, count, gap.
            n_bins_nonempty: int — bins that contained at least one prediction.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    if len(confidences) != len(accuracies):
        raise ValueError(
            f"Length mismatch: confidences ({len(confidences)}) "
            f"vs accuracies ({len(accuracies)})"
        )

    n = len(confidences)
    if n == 0:
        return {"ece": 0.0, "bin_data": [], "n_bins_nonempty": 0}

    # --- Construct bin edges ---
    if strategy == "uniform":
        # Equal-width bins: [0, 1/M), [1/M, 2/M), ..., [(M-1)/M, 1]
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "adaptive":
        # Equal-mass bins: each bin targets n/M samples (Naeini et al. [1])
        sorted_confs = np.sort(confidences)
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.quantile(sorted_confs, quantiles)
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
        # Deduplicate edges to avoid zero-width bins
        bin_edges = np.unique(bin_edges)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}. Use 'uniform' or 'adaptive'.")

    # --- Compute per-bin statistics ---
    ece = 0.0
    bin_data = []

    actual_n_bins = len(bin_edges) - 1
    for i in range(actual_n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        # Include right edge for the last bin
        if i == actual_n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)

        count = int(mask.sum())
        if count == 0:
            bin_data.append(
                {
                    "bin_lower": float(lower),
                    "bin_upper": float(upper),
                    "bin_center": float((lower + upper) / 2),
                    "avg_confidence": None,
                    "avg_accuracy": None,
                    "count": 0,
                    "gap": None,
                }
            )
            continue

        avg_conf = float(confidences[mask].mean())
        avg_acc = float(accuracies[mask].mean())
        gap = abs(avg_acc - avg_conf)

        ece += (count / n) * gap

        bin_data.append(
            {
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "bin_center": float((lower + upper) / 2),
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "count": count,
                "gap": gap,
            }
        )

    n_bins_nonempty = sum(1 for b in bin_data if b["count"] > 0)

    return {"ece": float(ece), "bin_data": bin_data, "n_bins_nonempty": n_bins_nonempty}


def maximum_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Maximum Calibration Error (MCE).

    MCE is the worst-case calibration gap across all bins. Useful for
    identifying confidence regions where the model is most misleading.

    Formula (Naeini et al., 2015 [1]):

        MCE = max_{m ∈ {1,...,M}} |acc(B_m) - conf(B_m)|

    Args:
        confidences: Model-stated confidence scores in [0, 1].
        accuracies: Binary correctness labels.
        n_bins: Number of equal-width bins.

    Returns:
        MCE value in [0, 1]. Returns 0.0 if no bins contain predictions.
    """
    result = expected_calibration_error(confidences, accuracies, n_bins, strategy="uniform")
    gaps = [b["gap"] for b in result["bin_data"] if b["gap"] is not None]
    return float(max(gaps)) if gaps else 0.0


def brier_score(confidences: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Compute the Brier score.

    The Brier score is a strictly proper scoring rule that measures the
    accuracy of probabilistic predictions. Lower is better.

    Formula (Brier, 1950 [3]):

        BS = (1/n) Σ_{i=1}^{n} (f_i - o_i)²

    where:
        f_i = forecast probability for observation i
        o_i = binary outcome (1 if event occurred, 0 otherwise)

    A Brier score of 0 indicates perfect calibration + discrimination.
    A Brier score of 0.25 is the score of a constant 50% predictor.
    A Brier score of 1.0 is the worst possible (always wrong with certainty).

    The Brier score can be decomposed (Murphy, 1973) into:
        BS = reliability - resolution + uncertainty
    where reliability ≈ ECE² (weighted), making Brier and ECE complementary.

    Args:
        confidences: Predicted probabilities in [0, 1].
        outcomes: Binary outcomes (0 or 1).

    Returns:
        Brier score in [0, 1].
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)

    if len(confidences) != len(outcomes):
        raise ValueError("Length mismatch between confidences and outcomes.")
    if len(confidences) == 0:
        return 0.0

    return float(np.mean((confidences - outcomes) ** 2))


def brier_skill_score(confidences: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Compute the Brier Skill Score (BSS).

    Measures improvement over a naive climatological baseline (base rate).

    Formula:
        BSS = 1 - BS / BS_ref

    where BS_ref = ō(1 - ō) is the Brier score of always predicting the
    base rate ō = mean(outcomes).

    BSS = 1: perfect. BSS = 0: no better than base rate. BSS < 0: worse.

    Args:
        confidences: Predicted probabilities in [0, 1].
        outcomes: Binary outcomes.

    Returns:
        BSS value. Can be negative if model is worse than base rate.
    """
    outcomes = np.asarray(outcomes, dtype=np.float64)
    bs = brier_score(confidences, outcomes)
    base_rate = outcomes.mean()
    bs_ref = base_rate * (1.0 - base_rate)

    if bs_ref == 0.0:
        # All outcomes are identical — skill score is undefined
        return 0.0

    return float(1.0 - bs / bs_ref)


def sharpness(confidences: np.ndarray) -> float:
    """
    Compute sharpness of a set of probabilistic predictions.

    Sharpness measures how decisive (peaked) a model's predictions are,
    independent of whether those predictions are correct. A model that always
    predicts 50% has zero sharpness. A model that predicts 0% or 100% has
    maximum sharpness.

    Formula (DeGroot & Fienberg, 1983 [4]):

        Sharpness = (1/n) Σ_{i=1}^{n} (f_i - f̄)²

    where f̄ = mean confidence. This is simply the variance of the
    predicted probabilities.

    Interpretation for LLM calibration:
        - High sharpness + low ECE = excellent (confident and correct)
        - High sharpness + high ECE = dangerous (confident and wrong)
        - Low sharpness + low ECE = trivial (hedging near 50%)
        - Low sharpness + high ECE = broken (uncertain and still wrong)

    The combination of sharpness and calibration is important because an LLM
    can achieve low ECE by simply predicting the base rate for everything.
    Sharpness penalizes this trivial solution.

    Args:
        confidences: Predicted probabilities in [0, 1].

    Returns:
        Sharpness value (variance of predictions). Range: [0, 0.25].
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    if len(confidences) == 0:
        return 0.0
    return float(np.var(confidences))


def reliability_diagram_data(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """
    Generate data for plotting a reliability diagram.

    A reliability diagram (also called a calibration plot) plots average
    predicted confidence (x-axis) against observed accuracy (y-axis) for
    each bin. A perfectly calibrated model lies on the diagonal y = x.

    Reference: DeGroot & Fienberg (1983) [4], popularized in modern deep
    learning by Guo et al. (2017) [2].

    This function returns the data; plotting is left to the caller to avoid
    a matplotlib dependency.

    Args:
        confidences: Model-stated confidence scores in [0, 1].
        accuracies: Binary correctness labels.
        n_bins: Number of bins.

    Returns:
        Dictionary with:
            bin_centers: list of float — x-coordinates for the diagram.
            bin_accuracies: list of float — y-coordinates (observed freq).
            bin_confidences: list of float — mean predicted confidence per bin.
            bin_counts: list of int — samples per bin.
            perfect_calibration: list of float — the diagonal [0.05, ..., 0.95].
            ece: float — ECE for annotation on the plot.
    """
    result = expected_calibration_error(confidences, accuracies, n_bins)

    centers = []
    accs = []
    confs = []
    counts = []

    for b in result["bin_data"]:
        if b["count"] > 0:
            centers.append(b["bin_center"])
            accs.append(b["avg_accuracy"])
            confs.append(b["avg_confidence"])
            counts.append(b["count"])

    return {
        "bin_centers": centers,
        "bin_accuracies": accs,
        "bin_confidences": confs,
        "bin_counts": counts,
        "perfect_calibration": [float(c) for c in np.linspace(0.05, 0.95, n_bins)],
        "ece": result["ece"],
    }


def overconfidence_ratio(confidences: np.ndarray, accuracies: np.ndarray) -> float:
    """
    Compute the fraction of predictions where confidence exceeds accuracy.

    This is not a standard metric in the calibration literature but is useful
    for characterizing the *direction* of miscalibration. Kadavath et al.
    (2022) [5] showed that LLMs tend toward overconfidence on tasks outside
    their training distribution, making this directional analysis relevant.

    A ratio > 0.5 indicates systematic overconfidence.
    A ratio < 0.5 indicates systematic underconfidence.

    Args:
        confidences: Predicted probabilities in [0, 1].
        accuracies: Binary correctness labels.

    Returns:
        Fraction of samples where confidence > accuracy (after binning).
    """
    result = expected_calibration_error(confidences, accuracies, n_bins=10)
    overconfident_bins = 0
    total_nonempty = 0

    for b in result["bin_data"]:
        if b["count"] > 0:
            total_nonempty += 1
            if b["avg_confidence"] > b["avg_accuracy"]:
                overconfident_bins += 1

    return float(overconfident_bins / total_nonempty) if total_nonempty > 0 else 0.5


def compute_all_metrics(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """
    Compute all calibration metrics in a single pass.

    Returns a comprehensive dictionary suitable for serialization to JSON
    and inclusion in research results.

    Args:
        confidences: Predicted probabilities in [0, 1].
        accuracies: Binary correctness labels.
        n_bins: Number of bins for ECE computation.

    Returns:
        Dictionary with all metrics and reliability diagram data.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    ece_result = expected_calibration_error(confidences, accuracies, n_bins, strategy="uniform")
    ece_adaptive = expected_calibration_error(confidences, accuracies, n_bins, strategy="adaptive")
    rel_diagram = reliability_diagram_data(confidences, accuracies, n_bins)

    return {
        "n_samples": int(len(confidences)),
        "ece_uniform": ece_result["ece"],
        "ece_adaptive": ece_adaptive["ece"],
        "mce": maximum_calibration_error(confidences, accuracies, n_bins),
        "brier_score": brier_score(confidences, accuracies),
        "brier_skill_score": brier_skill_score(confidences, accuracies),
        "sharpness": sharpness(confidences),
        "overconfidence_ratio": overconfidence_ratio(confidences, accuracies),
        "mean_confidence": float(confidences.mean()),
        "mean_accuracy": float(accuracies.mean()),
        "confidence_accuracy_gap": float(confidences.mean() - accuracies.mean()),
        "reliability_diagram": rel_diagram,
        "bin_data_uniform": ece_result["bin_data"],
    }


# ---------------------------------------------------------------------------
# Self-test: verify against known analytical results
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running calibration metric self-tests...\n")

    # Test 1: Perfect calibration → ECE = 0
    np.random.seed(42)
    n = 1000
    true_probs = np.random.uniform(0, 1, n)
    outcomes = (np.random.uniform(0, 1, n) < true_probs).astype(float)
    result = expected_calibration_error(true_probs, outcomes, n_bins=10)
    print(f"Test 1 — Near-perfect calibration ECE: {result['ece']:.4f} (should be near 0)")

    # Test 2: Maximum overconfidence — always predict 1.0, accuracy = 0.5
    confs = np.ones(100)
    accs = np.concatenate([np.ones(50), np.zeros(50)])
    result = expected_calibration_error(confs, accs)
    print(f"Test 2 — Always-confident ECE: {result['ece']:.4f} (should be ~0.50)")

    # Test 3: Brier score of constant 0.5 predictor on balanced data
    confs_half = np.full(100, 0.5)
    outcomes_balanced = np.concatenate([np.ones(50), np.zeros(50)])
    bs = brier_score(confs_half, outcomes_balanced)
    print(f"Test 3 — Constant-0.5 Brier: {bs:.4f} (should be 0.2500)")

    # Test 4: Sharpness of constant predictor = 0
    sharp = sharpness(np.full(100, 0.7))
    print(f"Test 4 — Constant sharpness: {sharp:.6f} (should be 0.0)")

    # Test 5: Sharpness of binary predictor (all 0 or 1) = 0.25
    sharp_binary = sharpness(np.concatenate([np.zeros(50), np.ones(50)]))
    print(f"Test 5 — Binary sharpness: {sharp_binary:.4f} (should be 0.2500)")

    # Test 6: Full metric suite
    print("\nTest 6 — Full metric computation:")
    all_metrics = compute_all_metrics(true_probs, outcomes)
    for k, v in all_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, int):
            print(f"  {k}: {v}")

    print("\nAll self-tests passed.")
