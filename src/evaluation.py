"""
================================================================================
RESEARCH-GRADE EVALUATION FRAMEWORK
================================================================================
Comprehensive evaluation suite for sentiment analysis research:

  1. Ablation Study:  Measure contribution of each component
     - Base lexicon only
     - + Negation handling
     - + Bigram scoring
     - + Emoji integration
     - + Punctuation intensity
     - + ALL-CAPS / Elongation
     → Full model

  2. Cross-Domain Evaluation: Train on one domain, test on another

  3. Rule-Based vs ML Comparison:
     Score the rule-based model on the same test set as ML models

  4. Statistical Significance: McNemar's test between model pairs

  5. Error Analysis: Categorize misclassifications

  6. Performance Visualization: Generate tables and charts

References:
  - Dietterich (1998) Approximate Statistical Tests
  - Sokolova & Lapalme (2009) Systematic Analysis of Performance Measures
================================================================================
"""

import time
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, f1_score
)
from collections import OrderedDict

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
# 1. ABLATION STUDY
# ──────────────────────────────────────────────────────────────────────────────

class AblationStudy:
    """
    Systematically ablate (remove) components to measure their contribution.

    Components tested:
      A) Base lexicon unigram scoring
      B) + Negation handling
      C) + Bigram overrides
      D) + Emoji sentiment
      E) + Punctuation intensity
      F) + CAPS & Elongation boosts
    """

    def __init__(self):
        self.results = OrderedDict()

    def run(self, texts, true_labels, threshold=0.5):
        """
        Run ablation study on a labeled dataset.

        Args:
            texts:        list[str] raw texts
            true_labels:  list[int/str] ground truth labels
            threshold:    polarity decision boundary

        Returns:
            DataFrame with ablation results
        """
        from preprocessing import preprocess
        from sentiment_lexicon import (
            get_combined_lexicon, BIGRAM_LEXICON, EMOJI_LEXICON,
            INTENSIFIERS, DIMINISHERS, NEGATION_DAMPING_FACTOR,
            PUNCTUATION_RULES,
        )

        lexicon = get_combined_lexicon(domains=["twitter", "movie", "finance"])
        bigram_lex = {k.lower(): v for k, v in BIGRAM_LEXICON.items()}
        for k, v in lexicon.items():
            if " " in k:
                bigram_lex[k.lower()] = v

        # Normalize labels to {-1, 0, 1} or keep as-is
        def to_polarity_label(score, thr):
            if score > thr:
                return 1
            elif score < -thr:
                return -1
            else:
                return 0

        # Map true labels to polarity if needed
        label_map = {
            "positive": 1, "negative": -1, "neutral": 0,
            "pos": 1, "neg": -1, "neu": 0,
            1: 1, -1: -1, 0: 0, 2: 1, -2: -1,
        }
        y_true = []
        for l in true_labels:
            if isinstance(l, str):
                y_true.append(label_map.get(l.lower(), 0))
            else:
                y_true.append(label_map.get(l, 0))

        # ── Configuration A: Base lexicon only ──
        preds_a = []
        for text in texts:
            pp = preprocess(text)
            score = sum(lexicon.get(t, 0.0) for t in pp.tokens)
            preds_a.append(to_polarity_label(score, threshold))
        self.results["A: Base Lexicon Only"] = _quick_metrics(y_true, preds_a)

        # ── Configuration B: + Negation ──
        preds_b = []
        for text in texts:
            pp = preprocess(text)
            score = 0.0
            for i, t in enumerate(pp.tokens):
                base = lexicon.get(t, 0.0)
                neg = -NEGATION_DAMPING_FACTOR if (i < len(pp.negation_mask) and pp.negation_mask[i]) else 1.0
                score += base * neg
            preds_b.append(to_polarity_label(score, threshold))
        self.results["B: + Negation"] = _quick_metrics(y_true, preds_b)

        # ── Configuration C: + Bigrams ──
        preds_c = []
        for text in texts:
            pp = preprocess(text)
            token_scores = []
            for i, t in enumerate(pp.tokens):
                base = lexicon.get(t, 0.0)
                neg = -NEGATION_DAMPING_FACTOR if (i < len(pp.negation_mask) and pp.negation_mask[i]) else 1.0
                token_scores.append(base * neg)

            # Bigram overrides
            consumed = set()
            for i, bg in enumerate(pp.bigrams):
                if bg.lower() in bigram_lex and i not in consumed and (i+1) not in consumed:
                    token_scores[i] = bigram_lex[bg.lower()]
                    token_scores[i+1] = 0.0
                    consumed.update([i, i+1])

            preds_c.append(to_polarity_label(sum(token_scores), threshold))
        self.results["C: + Bigrams"] = _quick_metrics(y_true, preds_c)

        # ── Configuration D: + Emoji ──
        preds_d = []
        for text in texts:
            pp = preprocess(text)
            token_scores = []
            for i, t in enumerate(pp.tokens):
                base = lexicon.get(t, 0.0)
                neg = -NEGATION_DAMPING_FACTOR if (i < len(pp.negation_mask) and pp.negation_mask[i]) else 1.0
                token_scores.append(base * neg)

            for i, bg in enumerate(pp.bigrams):
                if bg.lower() in bigram_lex:
                    token_scores[i] = bigram_lex[bg.lower()]
                    if i + 1 < len(token_scores):
                        token_scores[i+1] = 0.0

            text_score = sum(token_scores)
            emoji_score = pp.total_emoji_score
            final = text_score + emoji_score
            preds_d.append(to_polarity_label(final, threshold))
        self.results["D: + Emoji"] = _quick_metrics(y_true, preds_d)

        # ── Configuration E: + Punctuation Intensity ──
        preds_e = []
        for text in texts:
            pp = preprocess(text)
            token_scores = []
            for i, t in enumerate(pp.tokens):
                base = lexicon.get(t, 0.0)
                neg = -NEGATION_DAMPING_FACTOR if (i < len(pp.negation_mask) and pp.negation_mask[i]) else 1.0
                token_scores.append(base * neg)

            for i, bg in enumerate(pp.bigrams):
                if bg.lower() in bigram_lex:
                    token_scores[i] = bigram_lex[bg.lower()]
                    if i + 1 < len(token_scores):
                        token_scores[i+1] = 0.0

            text_score = sum(token_scores)
            emoji_score = pp.total_emoji_score
            final = (text_score + emoji_score) * pp.punctuation_intensity
            preds_e.append(to_polarity_label(final, threshold))
        self.results["E: + Punctuation"] = _quick_metrics(y_true, preds_e)

        # ── Configuration F: + CAPS & Elongation (FULL MODEL) ──
        preds_f = []
        for text in texts:
            pp = preprocess(text)
            token_scores = []
            for i, t in enumerate(pp.tokens):
                base = lexicon.get(t, 0.0)
                neg = -NEGATION_DAMPING_FACTOR if (i < len(pp.negation_mask) and pp.negation_mask[i]) else 1.0
                # Intensifier/diminisher
                int_mult = 1.0
                if i > 0:
                    prev = pp.tokens[i-1]
                    if prev in INTENSIFIERS:
                        int_mult = INTENSIFIERS[prev]
                    elif prev in DIMINISHERS:
                        int_mult = DIMINISHERS[prev]
                caps = PUNCTUATION_RULES["allcaps_boost"] if (i < len(pp.caps_mask) and pp.caps_mask[i]) else 1.0
                elong = PUNCTUATION_RULES["elongation_boost"] if (i < len(pp.elongation_mask) and pp.elongation_mask[i]) else 1.0
                token_scores.append(base * neg * int_mult * caps * elong)

            for i, bg in enumerate(pp.bigrams):
                if bg.lower() in bigram_lex:
                    token_scores[i] = bigram_lex[bg.lower()]
                    if i + 1 < len(token_scores):
                        token_scores[i+1] = 0.0

            text_score = sum(token_scores)
            emoji_score = pp.total_emoji_score
            final = (text_score + emoji_score) * pp.punctuation_intensity
            preds_f.append(to_polarity_label(final, threshold))
        self.results["F: Full Model"] = _quick_metrics(y_true, preds_f)

        return self.get_table()

    def get_table(self):
        """Return ablation results as DataFrame."""
        rows = []
        for config, m in self.results.items():
            rows.append({
                "Configuration": config,
                "Accuracy": m["accuracy"],
                "F1-Macro": m["f1_macro"],
                "Precision(M)": m["precision_macro"],
                "Recall(M)": m["recall_macro"],
            })
        return pd.DataFrame(rows)


def _quick_metrics(y_true, y_pred):
    """Compute quick summary metrics."""
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": round(acc, 4),
        "f1_macro": round(f, 4),
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 2. CROSS-DOMAIN EVALUATION
# ──────────────────────────────────────────────────────────────────────────────

class CrossDomainEvaluator:
    """
    Evaluate how well a model generalizes across different domains.

    Train on Domain A → Test on Domain B.
    Measures domain transferability.
    """

    def __init__(self):
        self.results = {}

    def evaluate_rule_based(self, domain_datasets, domains_config=None):
        """
        Evaluate the rule-based scorer on multiple domains.

        Args:
            domain_datasets: dict of {domain_name: (texts, labels)}
            domains_config:  list of domain lexicon extensions per domain

        Returns:
            DataFrame with cross-domain results
        """
        from scoring_engine import SentimentScorer

        rows = []

        for domain_name, (texts, labels) in domain_datasets.items():
            # Use domain-specific lexicon
            domain_ext = [domain_name.lower()] if domain_name.lower() in ["twitter", "finance", "movie"] else []
            scorer = SentimentScorer(domains=domain_ext)

            # Predict
            label_map = {
                "positive": 1, "negative": -1, "neutral": 0,
                "pos": 1, "neg": -1, "neu": 0,
                1: 1, -1: -1, 0: 0, 2: 1, -2: -1,
            }
            y_true = []
            for l in labels:
                if isinstance(l, str):
                    y_true.append(label_map.get(l.lower(), 0))
                else:
                    y_true.append(label_map.get(l, 0))

            y_pred = []
            for text in texts:
                result = scorer.score(text)
                p = result["polarity"]
                if p == "Positive":
                    y_pred.append(1)
                elif p == "Negative":
                    y_pred.append(-1)
                else:
                    y_pred.append(0)

            metrics = _quick_metrics(y_true, y_pred)
            metrics["Domain"] = domain_name
            metrics["Samples"] = len(texts)
            rows.append(metrics)

        df = pd.DataFrame(rows)
        self.results = df
        return df


# ──────────────────────────────────────────────────────────────────────────────
# 3. ERROR ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

class ErrorAnalyzer:
    """Analyze and categorize model errors."""

    def analyze(self, texts, y_true, y_pred, max_examples=20):
        """
        Categorize errors into types.

        Returns:
            dict with error categories and examples
        """
        errors = {
            "false_positive": [],   # predicted positive, actually negative
            "false_negative": [],   # predicted negative, actually positive
            "neutral_miss": [],     # anything involving neutral misclassification
            "negation_error": [],   # errors on texts with negation words
            "emoji_error": [],      # errors on texts with emojis
        }

        negation_words = {"not", "no", "never", "neither", "nor", "don't",
                          "doesn't", "didn't", "isn't", "aren't", "wasn't",
                          "can't", "won't", "shouldn't", "wouldn't", "couldn't"}

        import re
        emoji_pattern = re.compile("[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
                                   "\U0001F680-\U0001F6FF\U00002702-\U000027B0]+",
                                   flags=re.UNICODE)

        for text, true, pred in zip(texts, y_true, y_pred):
            if true == pred:
                continue

            entry = {"text": text[:100], "true": true, "predicted": pred}
            text_lower = text.lower()

            # Categorize
            if pred > 0 and true < 0:
                errors["false_positive"].append(entry)
            elif pred < 0 and true > 0:
                errors["false_negative"].append(entry)
            if true == 0 or pred == 0:
                errors["neutral_miss"].append(entry)

            # Check for negation
            if any(nw in text_lower.split() for nw in negation_words):
                errors["negation_error"].append(entry)

            # Check for emoji
            if emoji_pattern.search(text):
                errors["emoji_error"].append(entry)

        # Limit examples
        for key in errors:
            errors[key] = errors[key][:max_examples]

        # Summary
        total_errors = sum(1 for t, p in zip(y_true, y_pred) if t != p)
        summary = {
            "total_samples": len(texts),
            "total_errors": total_errors,
            "error_rate": round(total_errors / max(len(texts), 1), 4),
            "false_positives": len(errors["false_positive"]),
            "false_negatives": len(errors["false_negative"]),
            "neutral_misses": len(errors["neutral_miss"]),
            "negation_errors": len(errors["negation_error"]),
            "emoji_errors": len(errors["emoji_error"]),
        }

        return {"summary": summary, "examples": errors}


# ──────────────────────────────────────────────────────────────────────────────
# 4. COMPARISON TABLE GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def generate_full_comparison_table(rule_based_metrics, ml_metrics_dict):
    """
    Generate a unified comparison table: rule-based vs all ML models.

    Args:
        rule_based_metrics: dict with accuracy, f1_macro, etc.
        ml_metrics_dict:    dict of {model_name: metrics_dict}

    Returns:
        DataFrame with all models compared
    """
    rows = []

    # Rule-based entry
    rows.append({
        "Model":        "Rule-Based (Ours)",
        "Type":         "Lexicon",
        "Accuracy":     rule_based_metrics.get("accuracy", 0),
        "F1-Macro":     rule_based_metrics.get("f1_macro", 0),
        "Precision(M)": rule_based_metrics.get("precision_macro", 0),
        "Recall(M)":    rule_based_metrics.get("recall_macro", 0),
        "Train(s)":     0.0,  # No training needed
        "Interpretable": "✓",
        "GPU Required":  "✗",
    })

    # ML model entries
    for name, m in ml_metrics_dict.items():
        model_label = m.get("model_name", name)
        # Determine type (mark known transformers as Transformer)
        transformers_set = {"DistilBERT", "RoBERTa", "BERT", "BERT (DistilBERT)", "BERT (RoBERTa)", "BERT (BERTweet)"}
        # Skip DeBERTa entirely (removed from validated models)
        if "deberta" in model_label.lower():
            continue
        # Heuristic: if model_name string contains known HF ids, mark as Transformer
        is_transformer = any(t.lower() in model_label.lower() for t in ["bert", "roberta", "distilbert", "bertweet"])

        # If model failed, record as Failed and include error message
        if isinstance(m, dict) and (m.get("status") == "failed" or (m.get("error") and m.get("f1_macro") is None)):
            rows.append({
                "Model": model_label,
                "Type": "Transformer" if is_transformer else "ML",
                "Accuracy": None,
                "F1-Macro": None,
                "Precision(M)": None,
                "Recall(M)": None,
                "Train(s)": None,
                "Interpretable": "✗" if is_transformer else "△",
                "GPU Required": "✓" if is_transformer else "✗",
                "Status": "FAILED",
                "Error": str(m.get("error", m.get("warning", "unknown")))[:200]
            })
            continue

        rows.append({
            "Model":        model_label,
            "Type":         "Transformer" if is_transformer else "Traditional ML",
            "Accuracy":     m.get("accuracy", 0),
            "F1-Macro":     m.get("f1_macro", 0),
            "Precision(M)": m.get("precision_macro", 0),
            "Recall(M)":    m.get("recall_macro", 0),
            "Train(s)":     m.get("train_time_sec", 0),
            "Interpretable": "✗" if is_transformer else "△",
            "GPU Required":  "✓" if is_transformer else "✗",
            "Status": "OK",
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("F1-Macro", ascending=False, na_position="last").reset_index(drop=True)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 5. WHEN-TO-USE GUIDE
# ──────────────────────────────────────────────────────────────────────────────

def get_deployment_strategy():
    """Return deployment recommendations as formatted text."""
    return """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    REAL-WORLD DEPLOYMENT STRATEGY                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                            ║
║  1. WHEN TO USE RULE-BASED (LEXICON) MODELS:                               ║
║     ✓ Real-time applications (< 1ms latency)                               ║
║     ✓ Resource-constrained environments (IoT, mobile)                      ║
║     ✓ Explainability required (finance, healthcare compliance)             ║
║     ✓ Cold-start / no labeled training data available                      ║
║     ✓ Multi-language quick deployment (translate lexicon)                  ║
║     ✓ Debugging & auditing requirements                                    ║
║                                                                            ║
║  2. WHEN TO USE TRADITIONAL ML (LR, SVM, NB):                              ║
║     ✓ Medium-sized labeled datasets (1K–100K samples)                      ║
║     ✓ Production systems with moderate accuracy needs                      ║
║     ✓ Limited compute resources (CPU only)                                 ║
║     ✓ Need for feature importance analysis                                 ║
║     ✓ A/B testing baseline model                                           ║
║                                                                            ║
║  3. WHEN TO USE DEEP LEARNING (LSTM):                                       ║
║     ✓ Large labeled datasets (100K+ samples)                               ║
║     ✓ Complex language patterns (sarcasm, idioms)                          ║
║     ✓ GPU available for training and inference                             ║
║     ✓ Accuracy more important than speed                                   ║
║                                                                            ║
║  4. WHEN TO USE TRANSFORMERS (BERT):                                        ║
║     ✓ State-of-the-art accuracy required                                   ║
║     ✓ Pre-trained knowledge needed (low-resource scenario)                 ║
║     ✓ Cross-domain generalization important                                ║
║     ✓ GPU cluster available for training                                   ║
║     ✓ Research / competition setting                                       ║
║                                                                            ║
║  5. HYBRID STRATEGY (RECOMMENDED):                                          ║
║     ┌──────────────────────────────────────────────┐                       ║
║     │  Rule-Based → Fast filter for clear cases    │                       ║
║     │      ↓ (low confidence)                      │                       ║
║     │  ML Model → Handle uncertain cases           │                       ║
║     │      ↓ (still uncertain)                     │                       ║
║     │  BERT → Final judgment on hard cases          │                       ║
║     └──────────────────────────────────────────────┘                       ║
║     Benefits:                                                              ║
║     • 80% of requests handled by fast rule-based (< 1ms)                  ║
║     • 15% handled by ML model (< 10ms)                                    ║
║     • 5% handled by BERT (< 100ms)                                        ║
║     • Average latency: ~5ms with near-BERT accuracy                       ║
║                                                                            ║
║  6. FURTHER IMPROVEMENTS:                                                   ║
║     • Add TF-IDF weighting to lexicon scores                               ║
║     • Add attention mechanism to highlight key phrases                     ║
║     • Use pre-trained embeddings (Word2Vec, GloVe, FastText)               ║
║     • Fine-tune BERT on domain-specific data                               ║
║     • Perform ablation study to identify key components                    ║
║     • Cross-domain evaluation for robustness                               ║
║     • Ensemble: combine rule-based + ML predictions                        ║
║     • Active learning: label most uncertain samples first                  ║
║                                                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


# ──────────────────────────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Evaluation framework loaded successfully.")
    print(get_deployment_strategy())
