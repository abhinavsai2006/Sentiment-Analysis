"""
================================================================================
ADVANCED STATISTICAL ANALYSIS MODULE
================================================================================
IEEE journal-grade statistical testing suite implementing:

  1. Holm-Bonferroni correction for multiple comparisons
  2. Friedman test + Nemenyi post-hoc (Demšar 2006)
  3. Bootstrap confidence intervals (Efron & Tibshirani 1993)
  4. Cohen's d effect sizes (Sawilowsky 2009)
  5. Calibration analysis (Platt 1999, Niculescu-Mizil & Caruana 2005)
  6. Learning curves

References:
  - Demšar J. (2006) "Statistical Comparisons of Classifiers over Multiple
    Data Sets." JMLR, 7, 1-30.
  - Chicco D. & Jurman G. (2020) "The advantages of the Matthews correlation
    coefficient (MCC) over F1 score and accuracy." BMC Genomics.
  - Sawilowsky S. (2009) "New Effect Size Rules of Thumb." JTATE, 8(2).
================================================================================
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef,
    balanced_accuracy_score, precision_recall_fscore_support,
)
import logging

logger = logging.getLogger("sentiment_research.statistics")


# ══════════════════════════════════════════════════════════════════════════════
#  1. HOLM-BONFERRONI CORRECTION
# ══════════════════════════════════════════════════════════════════════════════

def holm_bonferroni_correction(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Apply Holm-Bonferroni step-down procedure for multiple comparisons.

    IEEE Justification:
        With k pairwise comparisons at α=0.05, the family-wise error rate
        (FWER) = 1 - (1-α)^k. For k=6 (4 models, C(4,2)=6 pairs), FWER ≈ 0.26.
        Holm-Bonferroni controls FWER while being less conservative than Bonferroni.

    Args:
        p_values: dict mapping comparison name → raw p-value
        alpha: significance level

    Returns:
        DataFrame with columns: Comparison, p_raw, p_adjusted, Significant, Rank
    """
    if not p_values:
        return pd.DataFrame(columns=["Comparison", "p_raw", "p_adjusted", "Significant", "Rank"])

    names = list(p_values.keys())
    raw_ps = [p_values[n] for n in names]
    k = len(raw_ps)

    # Sort by raw p-value (ascending)
    sorted_indices = np.argsort(raw_ps)
    sorted_names = [names[i] for i in sorted_indices]
    sorted_ps = [raw_ps[i] for i in sorted_indices]

    # Holm step-down: compare p_(i) with α / (k - i)
    adjusted_ps = []
    significant = []
    for rank, (name, p) in enumerate(zip(sorted_names, sorted_ps)):
        adj_alpha = alpha / (k - rank)
        adj_p = min(p * (k - rank), 1.0)  # adjusted p-value
        adjusted_ps.append(adj_p)
        significant.append(p < adj_alpha)

    df = pd.DataFrame({
        "Comparison": sorted_names,
        "p_raw": sorted_ps,
        "p_adjusted": adjusted_ps,
        "Significant": significant,
        "Rank": list(range(1, k + 1)),
    })
    logger.info(f"Holm-Bonferroni: {sum(significant)}/{k} significant at α={alpha}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  2. FRIEDMAN TEST + NEMENYI POST-HOC
# ══════════════════════════════════════════════════════════════════════════════

def friedman_nemenyi_test(
    fold_scores: Dict[str, List[float]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Friedman test for comparing multiple classifiers over multiple folds,
    followed by Nemenyi post-hoc test if Friedman is significant.

    IEEE Justification (Demšar 2006):
        The Friedman test is the recommended non-parametric alternative to
        repeated-measures ANOVA for comparing classifiers across datasets/folds.
        Nemenyi post-hoc identifies which pairs differ significantly.

    Args:
        fold_scores: dict mapping model_name → list of per-fold metric values
                     All lists must have the same length (n_folds).

    Returns:
        dict with friedman_statistic, friedman_p, significant, nemenyi_cd,
        mean_ranks, and pairwise comparison matrix.
    """
    fold_scores = {
        m: [float(s) for s in scores if np.isfinite(s)]
        for m, scores in fold_scores.items()
        if scores is not None and len(scores) >= 2
    }
    model_names = list(fold_scores.keys())
    if len(model_names) < 2:
        return {
            "friedman_chi2": None,
            "friedman_p": None,
            "friedman_significant": False,
            "n_folds": 0,
            "n_models": len(model_names),
            "mean_ranks": {},
            "nemenyi_cd": None,
            "nemenyi_pairwise": {},
        }
    k = len(model_names)  # number of models
    n = len(next(iter(fold_scores.values())))  # number of folds

    if any(len(v) != n for v in fold_scores.values()):
        raise ValueError("All fold score lists must have the same length for Friedman/Nemenyi testing.")

    # Build score matrix: shape (n_folds, k_models)
    score_matrix = np.array([fold_scores[m] for m in model_names]).T

    # Friedman test
    chi2, p_value = stats.friedmanchisquare(*[score_matrix[:, i] for i in range(k)])

    result = {
        "friedman_chi2": round(float(chi2), 4),
        "friedman_p": round(float(p_value), 6),
        "friedman_significant": p_value < alpha,
        "n_folds": n,
        "n_models": k,
    }

    # Compute average ranks
    ranks = np.zeros_like(score_matrix)
    for i in range(n):
        ranks[i] = stats.rankdata(-score_matrix[i])  # higher score = rank 1
    mean_ranks = ranks.mean(axis=0)
    result["mean_ranks"] = {m: round(float(r), 3) for m, r in zip(model_names, mean_ranks)}

    # Nemenyi critical difference (if Friedman significant)
    if p_value < alpha:
        # q_alpha values for Nemenyi test (from Demšar 2006, Table 5)
        # Approximation using studentized range / sqrt(2)
        from scipy.stats import studentized_range
        q_alpha = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
        cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))
        result["nemenyi_cd"] = round(float(cd), 4)

        # Pairwise significance matrix
        pairwise = {}
        for i in range(k):
            for j in range(i + 1, k):
                diff = abs(mean_ranks[i] - mean_ranks[j])
                sig = diff > cd
                pair_name = f"{model_names[i]} vs {model_names[j]}"
                pairwise[pair_name] = {
                    "rank_diff": round(float(diff), 4),
                    "cd": round(float(cd), 4),
                    "significant": bool(sig),
                }
        result["nemenyi_pairwise"] = pairwise
    else:
        result["nemenyi_cd"] = None
        result["nemenyi_pairwise"] = {}
        logger.info("Friedman not significant — skipping Nemenyi post-hoc.")

    logger.info(f"Friedman: χ²={chi2:.4f}, p={p_value:.6f}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  3. BOOTSTRAP CONFIDENCE INTERVALS
# ══════════════════════════════════════════════════════════════════════════════

def bootstrap_confidence_interval(
    y_true: List,
    y_pred: List,
    metric_fn: str = "f1_macro",
    n_iterations: int = 1000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Compute bootstrap confidence intervals for a classification metric.

    IEEE Justification (Efron & Tibshirani 1993):
        Point estimates (e.g., F1=0.75) are insufficient without uncertainty
        quantification. Bootstrap CI provides non-parametric confidence bands.

    Args:
        y_true: ground truth labels
        y_pred: predicted labels
        metric_fn: "accuracy", "f1_macro", "f1_weighted", "mcc", "balanced_accuracy"
        n_iterations: number of bootstrap samples
        ci_level: confidence level (default 0.95 for 95% CI)

    Returns:
        dict with point_estimate, ci_lower, ci_upper, ci_width, std
    """
    rng = np.random.RandomState(random_state)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    if n == 0:
        return {
            "metric": metric_fn,
            "point_estimate": None,
            "ci_lower": None,
            "ci_upper": None,
            "ci_width": None,
            "std": None,
            "n_bootstrap": 0,
        }

    # Metric function mapping
    metric_fns = {
        "accuracy": lambda yt, yp: accuracy_score(yt, yp),
        "f1_macro": lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        "f1_weighted": lambda yt, yp: f1_score(yt, yp, average="weighted", zero_division=0),
        "mcc": lambda yt, yp: matthews_corrcoef(yt, yp),
        "balanced_accuracy": lambda yt, yp: balanced_accuracy_score(yt, yp),
    }
    fn = metric_fns[metric_fn]

    # Point estimate
    point_est = fn(y_true, y_pred)

    # Bootstrap
    boot_scores = []
    for _ in range(n_iterations):
        idx = rng.randint(0, n, size=n)
        try:
            s = fn(y_true[idx], y_pred[idx])
            boot_scores.append(s)
        except (ValueError, ZeroDivisionError):
            continue

    boot_scores = np.array(boot_scores)
    if boot_scores.size == 0:
        return {
            "metric": metric_fn,
            "point_estimate": round(point_est, 4),
            "ci_lower": None,
            "ci_upper": None,
            "ci_width": None,
            "std": None,
            "n_bootstrap": 0,
        }
    alpha = 1 - ci_level
    ci_lower = float(np.percentile(boot_scores, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_scores, 100 * (1 - alpha / 2)))

    return {
        "metric": metric_fn,
        "point_estimate": round(point_est, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "ci_width": round(ci_upper - ci_lower, 4),
        "std": round(float(np.std(boot_scores)), 4),
        "n_bootstrap": len(boot_scores),
    }


def bootstrap_all_metrics(
    y_true: List,
    y_pred: List,
    n_iterations: int = 1000,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Compute bootstrap CIs for all standard metrics."""
    metrics = ["accuracy", "f1_macro", "f1_weighted", "mcc", "balanced_accuracy"]
    rows = []
    for m in metrics:
        result = bootstrap_confidence_interval(y_true, y_pred, m, n_iterations, ci_level)
        rows.append(result)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  4. COHEN'S d EFFECT SIZE
# ══════════════════════════════════════════════════════════════════════════════

def cohens_d(
    scores_a: List[float],
    scores_b: List[float],
) -> Dict[str, Any]:
    """
    Compute Cohen's d effect size between two sets of scores.

    Interpretation (Sawilowsky 2009):
        |d| < 0.2   → negligible
        0.2 ≤ |d| < 0.5 → small
        0.5 ≤ |d| < 0.8 → medium
        0.8 ≤ |d| < 1.2 → large
        |d| ≥ 1.2  → very large

    Args:
        scores_a: metric values for model A (e.g., per-fold F1)
        scores_b: metric values for model B

    Returns:
        dict with d, magnitude, mean_a, mean_b, pooled_std
    """
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)

    if len(a) < 2 or len(b) < 2:
        return {
            "cohens_d": 0.0,
            "magnitude": "negligible",
            "mean_a": round(float(np.mean(a)) if len(a) else 0.0, 4),
            "mean_b": round(float(np.mean(b)) if len(b) else 0.0, 4),
            "pooled_std": 0.0,
        }

    mean_a = np.mean(a)
    mean_b = np.mean(b)

    # Pooled standard deviation
    n_a, n_b = len(a), len(b)
    var_a, var_b = np.var(a, ddof=1), np.var(b, ddof=1)
    denom = max(n_a + n_b - 2, 1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / denom)

    d = (mean_a - mean_b) / max(pooled_std, 1e-10)

    abs_d = abs(d)
    if abs_d < 0.2:
        magnitude = "negligible"
    elif abs_d < 0.5:
        magnitude = "small"
    elif abs_d < 0.8:
        magnitude = "medium"
    elif abs_d < 1.2:
        magnitude = "large"
    else:
        magnitude = "very large"

    return {
        "cohens_d": round(float(d), 4),
        "magnitude": magnitude,
        "mean_a": round(float(mean_a), 4),
        "mean_b": round(float(mean_b), 4),
        "pooled_std": round(float(pooled_std), 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  5. COMPREHENSIVE PAIRWISE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def full_pairwise_analysis(
    all_cv_results: Dict[str, Dict],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Run complete pairwise statistical analysis between all model pairs.

    Includes:
      - Paired t-test (parametric)
      - Wilcoxon signed-rank (non-parametric)
      - Cohen's d effect size
      - Holm-Bonferroni correction

    Args:
        all_cv_results: dict from run_stratified_cv() with fold_metrics per model
        alpha: significance level

    Returns:
        dict with pairwise_results, holm_correction, summary
    """
    model_names = []
    fold_f1 = {}
    for name, res in all_cv_results.items():
        fold_metrics = res.get("fold_metrics") or []
        scores = [fm.get("f1_macro") for fm in fold_metrics if fm.get("f1_macro") is not None and np.isfinite(fm.get("f1_macro"))]
        if len(scores) >= 2:
            model_names.append(name)
            fold_f1[name] = scores

    k = len(model_names)
    if k < 2:
        return {
            "pairwise": {},
            "holm_bonferroni": pd.DataFrame(columns=["Comparison", "p_raw", "p_adjusted", "Significant", "Rank"]),
            "friedman_nemenyi": {
                "friedman_chi2": None,
                "friedman_p": None,
                "friedman_significant": False,
                "n_folds": 0,
                "n_models": k,
                "mean_ranks": {},
                "nemenyi_cd": None,
                "nemenyi_pairwise": {},
            },
            "n_comparisons": 0,
        }

    # All pairwise comparisons
    pairwise = {}
    raw_p_values = {}

    for i in range(k):
        for j in range(i + 1, k):
            name_a, name_b = model_names[i], model_names[j]
            pair_key = f"{name_a} vs {name_b}"

            f1_a = fold_f1[name_a]
            f1_b = fold_f1[name_b]

            if len(f1_a) != len(f1_b) or len(f1_a) < 2:
                continue

            # Paired t-test
            t_stat, t_p = stats.ttest_rel(f1_a, f1_b)

            # Wilcoxon signed-rank (non-parametric alternative)
            try:
                w_stat, w_p = stats.wilcoxon(f1_a, f1_b)
            except ValueError:
                w_stat, w_p = 0.0, 1.0

            # Cohen's d
            effect = cohens_d(f1_a, f1_b)

            pairwise[pair_key] = {
                "ttest_t": round(float(t_stat), 4),
                "ttest_p": round(float(t_p), 6),
                "wilcoxon_w": round(float(w_stat), 4),
                "wilcoxon_p": round(float(w_p), 6),
                **effect,
            }
            if np.isfinite(t_p):
                raw_p_values[pair_key] = float(t_p)

    # Holm-Bonferroni correction
    holm_df = holm_bonferroni_correction(raw_p_values, alpha)

    # Friedman + Nemenyi
    friedman = friedman_nemenyi_test(fold_f1, alpha)

    return {
        "pairwise": pairwise,
        "holm_bonferroni": holm_df,
        "friedman_nemenyi": friedman,
        "n_comparisons": len(pairwise),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  6. LEARNING CURVES
# ══════════════════════════════════════════════════════════════════════════════

def compute_learning_curves(
    X_train,
    y_train,
    model_factory,
    train_sizes: Optional[List[float]] = None,
    cv: int = 5,
    scoring: str = "f1_macro",
) -> Dict[str, Any]:
    """
    Compute learning curves showing performance vs training set size.

    Args:
        X_train: training feature matrix
        y_train: training labels
        model_factory: callable returning a fresh model instance
        train_sizes: list of fractions (default: [0.1, 0.2, ..., 1.0])
        cv: cross-validation folds
        scoring: sklearn scoring metric

    Returns:
        dict with train_sizes, train_scores_mean/std, val_scores_mean/std
    """
    from sklearn.model_selection import learning_curve

    if train_sizes is None:
        train_sizes = [0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 0.9, 1.0]

    model = model_factory()
    train_sizes_abs, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=train_sizes,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        random_state=42,
    )

    return {
        "train_sizes": train_sizes_abs.tolist(),
        "train_scores_mean": np.mean(train_scores, axis=1).tolist(),
        "train_scores_std": np.std(train_scores, axis=1).tolist(),
        "val_scores_mean": np.mean(val_scores, axis=1).tolist(),
        "val_scores_std": np.std(val_scores, axis=1).tolist(),
    }
