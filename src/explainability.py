"""
================================================================================
EXPLAINABLE AI (XAI) MODULE
================================================================================
Publication-grade explainability framework implementing:

  1. SHAP explanations (Lundberg & Lee, 2017)
  2. LIME explanations (Ribeiro et al., 2016)
  3. Attention rollout visualization
  4. Token contribution maps
  5. Confidence calibration analysis (Platt 1999)
  6. Uncertainty estimation

References:
  - Lundberg S. & Lee S. (2017) "A Unified Approach to Interpreting Model
    Predictions." NeurIPS.
  - Ribeiro M. et al. (2016) "Why Should I Trust You? Explaining the
    Predictions of Any Classifier." KDD.
  - Guo et al. (2017) "On Calibration of Modern Neural Networks." ICML.
================================================================================
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
import warnings

logger = logging.getLogger("sentiment_research.xai")


# ══════════════════════════════════════════════════════════════════════════════
#  1. SHAP EXPLAINER (CLASSICAL ML)
# ══════════════════════════════════════════════════════════════════════════════

def explain_with_shap(
    model,
    X_train,
    X_test,
    feature_names: Optional[List[str]] = None,
    n_samples: int = 100,
    n_background: int = 100,
) -> Dict[str, Any]:
    """
    Compute SHAP values for classical ML models.

    Uses KernelSHAP for model-agnostic explanations.

    Args:
        model: fitted sklearn model with predict_proba
        X_train: training features (for background distribution)
        X_test: test features to explain
        feature_names: optional feature names
        n_samples: number of test samples to explain
        n_background: number of background samples for KernelSHAP

    Returns:
        dict with shap_values, feature_importance, top_features
    """
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed. pip install shap")
        return {"error": "shap not installed"}

    # Select subset for explanation
    if hasattr(X_train, 'toarray'):
        bg = X_train[:n_background].toarray()
        test = X_test[:n_samples].toarray()
    else:
        bg = np.array(X_train[:n_background])
        test = np.array(X_test[:n_samples])

    # Create explainer
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        shap_values = explainer.shap_values(test)

    # Feature importance (mean |SHAP|)
    if isinstance(shap_values, list):
        # Multi-class: average across classes
        mean_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    else:
        mean_shap = np.abs(shap_values).mean(axis=0)

    # Top features
    if feature_names is None:
        feature_names = [f"f_{i}" for i in range(len(mean_shap))]

    top_idx = np.argsort(mean_shap)[-20:][::-1]
    top_features = [(feature_names[i], round(float(mean_shap[i]), 6)) for i in top_idx]

    return {
        "shap_values": shap_values,
        "feature_importance": mean_shap,
        "top_features": top_features,
        "n_explained": n_samples,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  2. LIME EXPLAINER
# ══════════════════════════════════════════════════════════════════════════════

def explain_with_lime(
    model_predict_fn,
    texts: List[str],
    class_names: Optional[List[str]] = None,
    n_samples: int = 5,
    n_features: int = 15,
) -> Dict[str, Any]:
    """
    LIME text explanations for individual predictions.

    Args:
        model_predict_fn: callable returning class probabilities for a list of texts
        texts: list of texts to explain
        class_names: names of classes
        n_samples: number of texts to explain
        n_features: number of top features per explanation

    Returns:
        dict with explanations, top_words_per_sample
    """
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        logger.warning("LIME not installed. pip install lime")
        return {"error": "lime not installed"}

    if class_names is None:
        class_names = ["Negative", "Positive"]

    explainer = LimeTextExplainer(class_names=class_names)
    explanations = []

    for i, text in enumerate(texts[:n_samples]):
        try:
            exp = explainer.explain_instance(
                text, model_predict_fn,
                num_features=n_features,
                num_samples=500,
            )
            top_words = exp.as_list()
            explanations.append({
                "text": text[:200],
                "predicted_class": class_names[np.argmax(model_predict_fn([text])[0])],
                "top_words": top_words,
                "explanation_html": exp.as_html() if hasattr(exp, 'as_html') else None,
            })
        except Exception as e:
            logger.warning(f"LIME failed for sample {i}: {e}")
            continue

    return {
        "explanations": explanations,
        "n_explained": len(explanations),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  3. ATTENTION ROLLOUT
# ══════════════════════════════════════════════════════════════════════════════

def attention_rollout(
    attention_weights: List[np.ndarray],
) -> np.ndarray:
    """
    Compute attention rollout across transformer layers.

    Following Abnar & Zuidema (2020): "Quantifying Attention Flow in
    Transformers."

    Attention rollout recursively combines attention across layers:
        R_0 = I
        R_l = 0.5 * A_l + 0.5 * I  (add residual connection)
        Rollout = R_L × R_{L-1} × ... × R_1

    Args:
        attention_weights: list of (num_heads, seq_len, seq_len) per layer

    Returns:
        (seq_len,) attention rollout from [CLS] token to all other tokens
    """
    num_layers = len(attention_weights)
    seq_len = attention_weights[0].shape[-1]

    # Initialise with identity (residual connections)
    rollout = np.eye(seq_len)

    for attn in attention_weights:
        # Average across heads
        if attn.ndim == 3:
            attn_avg = attn.mean(axis=0)  # (seq_len, seq_len)
        else:
            attn_avg = attn

        # Add residual connection
        attn_with_residual = 0.5 * attn_avg + 0.5 * np.eye(seq_len)

        # Normalise rows
        attn_with_residual = attn_with_residual / attn_with_residual.sum(axis=-1, keepdims=True)

        # Accumulate
        rollout = rollout @ attn_with_residual

    # Return [CLS] row (attention from [CLS] to each token)
    return rollout[0]


# ══════════════════════════════════════════════════════════════════════════════
#  4. TOKEN CONTRIBUTION MAP
# ══════════════════════════════════════════════════════════════════════════════

def compute_token_contributions(
    tokens: List[str],
    attention_scores: np.ndarray,
    lexicon_scores: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Compute per-token contribution map combining attention and lexicon scores.

    Args:
        tokens: list of tokens
        attention_scores: attention weights from [CLS] to each token
        lexicon_scores: optional lexicon scores per token

    Returns:
        DataFrame with Token, Attention, Lexicon, Combined columns
    """
    n = min(len(tokens), len(attention_scores))

    if lexicon_scores is None:
        lexicon_scores = [0.0] * n

    # Normalise attention to sum to 1
    attn = attention_scores[:n]
    attn = attn / max(attn.sum(), 1e-10)

    # Combined score: attention × |lexicon|
    combined = attn * np.abs(np.array(lexicon_scores[:n]))

    df = pd.DataFrame({
        "Token": tokens[:n],
        "Attention": np.round(attn, 4),
        "Lexicon": np.round(np.array(lexicon_scores[:n]), 3),
        "Combined": np.round(combined, 4),
    })

    return df.sort_values("Combined", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
#  5. CONFIDENCE CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

def calibration_analysis(
    y_true: List,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute calibration metrics and reliability diagram data.

    A well-calibrated model's predicted probability should match the
    empirical accuracy within each bin.

    Metrics:
        ECE: Expected Calibration Error (Naeini et al., 2015)
        MCE: Maximum Calibration Error
        Brier Score: Mean squared error of probabilities

    Args:
        y_true: ground truth labels (binary: 0/1)
        y_prob: predicted probabilities for positive class (n_samples,)
        n_bins: number of bins for reliability diagram

    Returns:
        dict with ece, mce, brier, bin_data (for plotting)
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    # Bin edges
    bin_edges = np.linspace(0, 1, n_bins + 1)

    bin_data = []
    total_ece = 0.0
    total_mce = 0.0

    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        n_in_bin = mask.sum()

        if n_in_bin > 0:
            avg_confidence = y_prob[mask].mean()
            avg_accuracy = y_true[mask].mean()
            gap = abs(avg_accuracy - avg_confidence)

            total_ece += gap * n_in_bin / len(y_true)
            total_mce = max(total_mce, gap)

            bin_data.append({
                "bin_lower": round(bin_edges[i], 2),
                "bin_upper": round(bin_edges[i + 1], 2),
                "avg_confidence": round(float(avg_confidence), 4),
                "avg_accuracy": round(float(avg_accuracy), 4),
                "n_samples": int(n_in_bin),
                "gap": round(float(gap), 4),
            })

    # Brier score
    brier = float(np.mean((y_prob - y_true) ** 2))

    return {
        "ece": round(float(total_ece), 4),
        "mce": round(float(total_mce), 4),
        "brier_score": round(brier, 4),
        "n_bins": n_bins,
        "bin_data": bin_data,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  6. UNCERTAINTY ESTIMATION
# ══════════════════════════════════════════════════════════════════════════════

def mc_dropout_uncertainty(
    model,
    tokenizer,
    texts: List[str],
    n_forward_passes: int = 20,
    max_len: int = 128,
) -> Dict[str, Any]:
    """
    Monte Carlo Dropout uncertainty estimation (Gal & Ghahramani, 2016).

    Runs multiple forward passes with dropout enabled to estimate
    predictive uncertainty.

    Returns:
        dict with mean_probs, std_probs, entropy for each sample
    """
    try:
        import torch
    except ImportError:
        return {"error": "torch not installed"}

    device = next(model.parameters()).device
    model.train()  # Enable dropout

    all_probs = []
    for _ in range(n_forward_passes):
        with torch.no_grad():
            encodings = tokenizer(
                texts, truncation=True, padding=True,
                max_length=max_len, return_tensors="pt",
            )
            input_ids = encodings["input_ids"].to(device)
            attn_mask = encodings["attention_mask"].to(device)

            if hasattr(model, 'forward') and 'lex_scores' in model.forward.__code__.co_varnames:
                # LGA model — pass dummy lex scores
                lex_scores = torch.zeros(input_ids.shape, dtype=torch.float).to(device)
                output = model(input_ids, attn_mask, lex_scores)
            else:
                output = model(input_ids, attention_mask=attn_mask)

            logits = output["logits"] if isinstance(output, dict) else output.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    model.eval()

    all_probs = np.array(all_probs)  # (n_passes, n_samples, n_classes)
    mean_probs = all_probs.mean(axis=0)
    std_probs = all_probs.std(axis=0)

    # Predictive entropy
    entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-10), axis=1)

    return {
        "mean_probs": mean_probs,
        "std_probs": std_probs,
        "entropy": entropy,
        "mean_entropy": round(float(entropy.mean()), 4),
        "n_forward_passes": n_forward_passes,
    }
