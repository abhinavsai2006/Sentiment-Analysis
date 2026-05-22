"""
================================================================================
CROSS-DOMAIN EVALUATION & ROBUSTNESS TESTING
================================================================================
Implements cross-domain transfer learning experiments and robustness analysis:

  1. Cross-domain transfer matrix (Train Domain A → Test Domain B)
  2. Domain generalisation evaluation
  3. Adversarial robustness testing
  4. Noise injection experiments (typos, slang, emoji corruption)
  5. Transfer degradation analysis

References:
  - Blitzer et al. (2007) "Biographies, Bollywood, Boom-boxes and Blenders:
    Domain Adaptation for Sentiment Classification." ACL.
  - Ribeiro et al. (2020) "Beyond Accuracy: Behavioral Testing of NLP Models
    with CheckList." ACL.
================================================================================
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import time
import random
import string
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import f1_score, accuracy_score
import logging

logger = logging.getLogger("sentiment_research.cross_domain")


# ══════════════════════════════════════════════════════════════════════════════
#  1. CROSS-DOMAIN TRANSFER MATRIX
# ══════════════════════════════════════════════════════════════════════════════

def compute_transfer_matrix(
    domain_data: Dict[str, Tuple[List[str], List]],
    model_factory,
    feature_extractor=None,
    max_samples: int = 2000,
) -> pd.DataFrame:
    """
    Compute cross-domain transfer matrix: train on each domain, test on all others.

    Args:
        domain_data: dict mapping domain_name → (texts, labels)
        model_factory: callable returning a fresh sklearn model
        feature_extractor: TF-IDF vectoriser (fitted on combined corpus if None)
        max_samples: max samples per domain

    Returns:
        DataFrame with rows=train_domain, cols=test_domain, values=F1-Macro
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    domains = list(domain_data.keys())
    matrix = np.zeros((len(domains), len(domains)))

    # Create a combined TF-IDF if not provided
    if feature_extractor is None:
        all_texts = []
        for texts, _ in domain_data.values():
            all_texts.extend(texts[:max_samples])
        feature_extractor = TfidfVectorizer(
            max_features=10000, sublinear_tf=True, ngram_range=(1, 2)
        )
        feature_extractor.fit(all_texts)

    for i, train_domain in enumerate(domains):
        train_texts, train_labels = domain_data[train_domain]
        train_texts = train_texts[:max_samples]
        train_labels = train_labels[:max_samples]

        # Encode training data
        X_train = feature_extractor.transform(train_texts)

        # Train model
        model = model_factory()
        model.fit(X_train, train_labels)

        for j, test_domain in enumerate(domains):
            test_texts, test_labels = domain_data[test_domain]
            test_texts = test_texts[:max_samples]
            test_labels = test_labels[:max_samples]

            # Encode test data
            X_test = feature_extractor.transform(test_texts)

            # Predict
            y_pred = model.predict(X_test)
            f1 = f1_score(test_labels, y_pred, average="macro", zero_division=0)
            matrix[i, j] = round(f1, 4)

        logger.info(f"  Train={train_domain}: tested on {len(domains)} domains")

    df = pd.DataFrame(matrix, index=domains, columns=domains)
    df.index.name = "Train Domain →"
    df.columns.name = "Test Domain ↓"

    # Add average column
    df["Average"] = df.mean(axis=1).round(4)

    return df


def transfer_degradation_analysis(
    transfer_matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyse how much performance degrades when transferring across domains.

    Computes: degradation = in_domain_score - cross_domain_score
    """
    domains = list(transfer_matrix.index)
    rows = []

    for domain in domains:
        in_domain = transfer_matrix.loc[domain, domain]
        cross_domain_scores = [
            transfer_matrix.loc[domain, d] for d in domains if d != domain
        ]
        avg_cross = np.mean(cross_domain_scores) if cross_domain_scores else 0.0
        worst_cross = min(cross_domain_scores) if cross_domain_scores else 0.0

        rows.append({
            "Domain": domain,
            "In-Domain F1": round(float(in_domain), 4),
            "Avg Cross-Domain F1": round(float(avg_cross), 4),
            "Worst Cross-Domain F1": round(float(worst_cross), 4),
            "Avg Degradation": round(float(in_domain - avg_cross), 4),
            "Max Degradation": round(float(in_domain - worst_cross), 4),
        })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  2. ROBUSTNESS TESTING
# ══════════════════════════════════════════════════════════════════════════════

def inject_typos(text: str, rate: float = 0.1, seed: int = 42) -> str:
    """Inject random character-level typos at given rate."""
    rng = random.Random(seed)
    chars = list(text)
    for i in range(len(chars)):
        if rng.random() < rate and chars[i].isalpha():
            op = rng.choice(["swap", "delete", "insert", "replace"])
            if op == "swap" and i < len(chars) - 1:
                chars[i], chars[i+1] = chars[i+1], chars[i]
            elif op == "delete":
                chars[i] = ""
            elif op == "insert":
                chars.insert(i, rng.choice(string.ascii_lowercase))
            elif op == "replace":
                chars[i] = rng.choice(string.ascii_lowercase)
    return "".join(chars)


def inject_slang(text: str) -> str:
    """Replace common words with slang/informal versions."""
    replacements = {
        "you": "u", "your": "ur", "are": "r", "before": "b4",
        "for": "4", "to": "2", "too": "2", "great": "gr8",
        "tonight": "2nite", "because": "cuz", "please": "pls",
        "people": "ppl", "with": "w/", "without": "w/o",
        "something": "smth", "about": "abt",
    }
    words = text.split()
    return " ".join([replacements.get(w.lower(), w) for w in words])


def corrupt_emojis(text: str, rate: float = 0.5, seed: int = 42) -> str:
    """Remove or replace emojis randomly."""
    import re
    rng = random.Random(seed)
    emoji_pattern = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF]",
        flags=re.UNICODE,
    )
    def maybe_remove(match):
        return "" if rng.random() < rate else match.group()
    return emoji_pattern.sub(maybe_remove, text)


def robustness_evaluation(
    model_predict_fn,
    texts: List[str],
    y_true: List,
    perturbation_types: Optional[List[str]] = None,
    typo_rates: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Evaluate model robustness under various text perturbations.

    Args:
        model_predict_fn: callable (texts) → predictions
        texts: original test texts
        y_true: ground truth labels
        perturbation_types: types of perturbation to apply
        typo_rates: typo injection rates to test

    Returns:
        DataFrame with perturbation type, rate, and F1 scores
    """
    if perturbation_types is None:
        perturbation_types = ["clean", "typos", "slang", "emoji_corrupt", "lowercase", "uppercase"]
    if typo_rates is None:
        typo_rates = [0.05, 0.1, 0.2, 0.3]

    rows = []

    # Clean baseline
    y_pred_clean = model_predict_fn(texts)
    f1_clean = f1_score(y_true, y_pred_clean, average="macro", zero_division=0)
    rows.append({
        "Perturbation": "Clean (Baseline)",
        "Rate": 0.0,
        "F1-Macro": round(f1_clean, 4),
        "Δ F1": 0.0,
    })

    for ptype in perturbation_types:
        if ptype == "clean":
            continue

        if ptype == "typos":
            for rate in typo_rates:
                perturbed = [inject_typos(t, rate) for t in texts]
                y_pred = model_predict_fn(perturbed)
                f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
                rows.append({
                    "Perturbation": f"Typos ({rate*100:.0f}%)",
                    "Rate": rate,
                    "F1-Macro": round(f1, 4),
                    "Δ F1": round(f1 - f1_clean, 4),
                })

        elif ptype == "slang":
            perturbed = [inject_slang(t) for t in texts]
            y_pred = model_predict_fn(perturbed)
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            rows.append({
                "Perturbation": "Slang Conversion",
                "Rate": 0.0,
                "F1-Macro": round(f1, 4),
                "Δ F1": round(f1 - f1_clean, 4),
            })

        elif ptype == "emoji_corrupt":
            perturbed = [corrupt_emojis(t) for t in texts]
            y_pred = model_predict_fn(perturbed)
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            rows.append({
                "Perturbation": "Emoji Corruption (50%)",
                "Rate": 0.5,
                "F1-Macro": round(f1, 4),
                "Δ F1": round(f1 - f1_clean, 4),
            })

        elif ptype == "lowercase":
            perturbed = [t.lower() for t in texts]
            y_pred = model_predict_fn(perturbed)
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            rows.append({
                "Perturbation": "All Lowercase",
                "Rate": 1.0,
                "F1-Macro": round(f1, 4),
                "Δ F1": round(f1 - f1_clean, 4),
            })

        elif ptype == "uppercase":
            perturbed = [t.upper() for t in texts]
            y_pred = model_predict_fn(perturbed)
            f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            rows.append({
                "Perturbation": "All Uppercase",
                "Rate": 1.0,
                "F1-Macro": round(f1, 4),
                "Δ F1": round(f1 - f1_clean, 4),
            })

    return pd.DataFrame(rows)
