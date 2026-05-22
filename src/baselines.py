"""
================================================================================
RESEARCH BASELINES MODULE
================================================================================
Implements standardised baselines required for IEEE journal submission:

  Rule-Based Baselines:
    1. VADER (Hutto & Gilbert, 2014)
    2. TextBlob (Loria, 2018)
    3. AFINN (Nielsen, 2011)
    4. Majority Class (trivial baseline)
    5. Random Baseline (stratified random)

  Each baseline returns a standardised metrics dict compatible with the
  existing ModelComparison framework.

References:
  - Hutto C.J. & Gilbert E. (2014) "VADER: A Parsimonious Rule-Based Model
    for Sentiment Analysis of Social Media Text." ICWSM.
  - Nielsen F.Å. (2011) "A new ANEW: Evaluation of a word list for sentiment
    analysis in microblogs." ESWC Workshop.
  - Loria S. (2018) "TextBlob: Simplified Text Processing." Python library.
================================================================================
"""

from __future__ import annotations
import time
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    matthews_corrcoef, balanced_accuracy_score, confusion_matrix,
    classification_report,
)
import logging

logger = logging.getLogger("sentiment_research.baselines")


def _compute_baseline_metrics(
    y_true: List,
    y_pred: List,
    model_name: str,
    elapsed: float,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute standard metrics dict (same format as ml_models._compute_metrics)."""
    accuracy = accuracy_score(y_true, y_pred)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "model_name": model_name,
        "accuracy": round(accuracy, 4),
        "precision_macro": round(prec_m, 4),
        "recall_macro": round(rec_m, 4),
        "f1_macro": round(f1_m, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted": round(rec_w, 4),
        "f1_weighted": round(f1_w, 4),
        "mcc": round(mcc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "train_time_sec": 0.0,
        "infer_time_sec": round(elapsed, 4),
        "samples_per_sec": round(len(y_true) / max(elapsed, 1e-6), 0),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  1. VADER BASELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_vader_baseline(
    texts: List[str],
    y_true: List,
    binary: bool = True,
    threshold: float = 0.05,
) -> Dict[str, Any]:
    """
    VADER sentiment baseline (Hutto & Gilbert, 2014).

    Uses compound score with threshold:
        compound > +threshold → Positive (1)
        compound < -threshold → Negative (-1)
        else → Neutral (0)

    For binary datasets (no neutral class), neutral → sign(compound) or 1.
    """
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        logger.warning("vaderSentiment not installed. pip install vaderSentiment")
        return {"model_name": "VADER", "error": "not installed", "f1_macro": 0.0}

    analyzer = SentimentIntensityAnalyzer()
    unique_labels = set(y_true)

    t0 = time.time()
    y_pred = []
    for text in texts:
        scores = analyzer.polarity_scores(str(text))
        compound = scores["compound"]

        if compound >= threshold:
            pred = 1
        elif compound <= -threshold:
            pred = -1
        else:
            pred = 0

        # Binary collapse: map neutral to nearest polarity
        if binary and 0 not in unique_labels:
            if pred == 0:
                pred = 1 if compound >= 0 else -1

        y_pred.append(pred)
    elapsed = time.time() - t0

    metrics = _compute_baseline_metrics(y_true, y_pred, "VADER (Hutto 2014)", elapsed)
    logger.info(f"VADER: Acc={metrics['accuracy']:.4f} F1={metrics['f1_macro']:.4f}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  2. TEXTBLOB BASELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_textblob_baseline(
    texts: List[str],
    y_true: List,
    binary: bool = True,
    threshold: float = 0.1,
) -> Dict[str, Any]:
    """
    TextBlob sentiment baseline (Loria, 2018).

    Uses polarity score ∈ [-1, +1]:
        polarity > +threshold → Positive
        polarity < -threshold → Negative
        else → Neutral
    """
    try:
        from textblob import TextBlob
    except ImportError:
        logger.warning("textblob not installed. pip install textblob")
        return {"model_name": "TextBlob", "error": "not installed", "f1_macro": 0.0}

    unique_labels = set(y_true)

    t0 = time.time()
    y_pred = []
    for text in texts:
        blob = TextBlob(str(text))
        polarity = blob.sentiment.polarity

        if polarity > threshold:
            pred = 1
        elif polarity < -threshold:
            pred = -1
        else:
            pred = 0

        if binary and 0 not in unique_labels:
            if pred == 0:
                pred = 1 if polarity >= 0 else -1

        y_pred.append(pred)
    elapsed = time.time() - t0

    metrics = _compute_baseline_metrics(y_true, y_pred, "TextBlob (Loria 2018)", elapsed)
    logger.info(f"TextBlob: Acc={metrics['accuracy']:.4f} F1={metrics['f1_macro']:.4f}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  3. AFINN BASELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_afinn_baseline(
    texts: List[str],
    y_true: List,
    binary: bool = True,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    AFINN word list baseline (Nielsen, 2011).

    AFINN scores words on integer scale [-5, +5].
    Total score is sum of word scores.
    """
    try:
        from afinn import Afinn
    except ImportError:
        logger.warning("afinn not installed. pip install afinn")
        return {"model_name": "AFINN", "error": "not installed", "f1_macro": 0.0}

    afinn = Afinn()
    unique_labels = set(y_true)

    t0 = time.time()
    y_pred = []
    for text in texts:
        score = afinn.score(str(text))

        if score > threshold:
            pred = 1
        elif score < -threshold:
            pred = -1
        else:
            pred = 0

        if binary and 0 not in unique_labels:
            if pred == 0:
                pred = 1 if score >= 0 else -1

        y_pred.append(pred)
    elapsed = time.time() - t0

    metrics = _compute_baseline_metrics(y_true, y_pred, "AFINN (Nielsen 2011)", elapsed)
    logger.info(f"AFINN: Acc={metrics['accuracy']:.4f} F1={metrics['f1_macro']:.4f}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  4. MAJORITY CLASS BASELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_majority_baseline(
    y_true: List,
) -> Dict[str, Any]:
    """
    Majority class baseline — predicts the most common label for all samples.

    IEEE Requirement: Every classification paper must report majority-class
    accuracy to prove models beat trivial prediction.
    """
    from collections import Counter
    counts = Counter(y_true)
    majority_label = counts.most_common(1)[0][0]

    t0 = time.time()
    y_pred = [majority_label] * len(y_true)
    elapsed = time.time() - t0

    metrics = _compute_baseline_metrics(y_true, y_pred, "Majority Class", elapsed)
    metrics["majority_label"] = majority_label
    metrics["majority_proportion"] = round(counts[majority_label] / len(y_true), 4)
    logger.info(f"Majority: label={majority_label}, proportion={metrics['majority_proportion']:.4f}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  5. RANDOM STRATIFIED BASELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_random_baseline(
    y_true: List,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Stratified random baseline — predicts labels with the same class
    distribution as the training set.
    """
    from collections import Counter
    rng = np.random.RandomState(random_state)
    counts = Counter(y_true)
    total = len(y_true)
    labels = list(counts.keys())
    probs = [counts[l] / total for l in labels]

    t0 = time.time()
    y_pred = rng.choice(labels, size=total, p=probs).tolist()
    elapsed = time.time() - t0

    metrics = _compute_baseline_metrics(y_true, y_pred, "Random (Stratified)", elapsed)
    logger.info(f"Random: Acc={metrics['accuracy']:.4f} F1={metrics['f1_macro']:.4f}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  6. RUN ALL BASELINES
# ══════════════════════════════════════════════════════════════════════════════

def run_all_baselines(
    texts: List[str],
    y_true: List,
    binary: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Run all rule-based and trivial baselines.

    Returns dict mapping baseline_name → metrics_dict.
    """
    results = {}

    # Trivial baselines (always available)
    results["Majority Class"] = run_majority_baseline(y_true)
    results["Random"] = run_random_baseline(y_true)

    # Rule-based baselines (may require optional packages)
    results["VADER"] = run_vader_baseline(texts, y_true, binary)
    results["TextBlob"] = run_textblob_baseline(texts, y_true, binary)
    results["AFINN"] = run_afinn_baseline(texts, y_true, binary)

    return results


def baselines_comparison_table(
    baseline_results: Dict[str, Dict],
    custom_rule_metrics: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Generate a formatted comparison table of all baselines.

    Args:
        baseline_results: output of run_all_baselines()
        custom_rule_metrics: metrics from our custom rule-based scorer

    Returns:
        DataFrame sorted by F1-Macro descending
    """
    import pandas as pd

    all_results = dict(baseline_results)
    if custom_rule_metrics:
        all_results["Ours (Rule-Based)"] = custom_rule_metrics

    rows = []
    for name, m in all_results.items():
        if m.get("error"):
            continue
        rows.append({
            "Model": m.get("model_name", name),
            "Accuracy": m.get("accuracy", 0.0),
            "F1-Macro": m.get("f1_macro", 0.0),
            "F1-Weighted": m.get("f1_weighted", 0.0),
            "MCC": m.get("mcc", 0.0),
            "Bal. Acc": m.get("balanced_accuracy", 0.0),
            "Speed (s/sec)": m.get("samples_per_sec", 0.0),
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("F1-Macro", ascending=False).reset_index(drop=True)
    return df
