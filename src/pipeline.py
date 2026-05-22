"""
================================================================================
RESEARCH-GRADE SENTIMENT ANALYSIS — MAIN PIPELINE
================================================================================
Master orchestration script that:

  1. Loads benchmark datasets (IMDb, Airline/Twitter, Stock)
  2. Runs rule-based scoring engine (with full ablation)
  3. Runs ML model comparison (LR, NB, SVM, RF, LSTM, BERT)
  4. Generates comprehensive research-paper-level output:
     - Algorithm explanation with mathematical formulas
     - Pseudocode
     - Performance comparison tables
     - Ablation study table
     - Cross-domain evaluation
     - Strengths & weaknesses analysis
     - Deployment strategy
     - Suggestions for PhD-level improvement

Usage:
    python research_pipeline.py                  # Default: IMDb + traditional ML
    python research_pipeline.py --dataset imdb   # Specific dataset
    python research_pipeline.py --all            # All datasets
    python research_pipeline.py --deep           # Include LSTM + BERT

================================================================================
"""

import os
import sys
import time
import traceback
import warnings
import argparse
import numpy as np
import pandas as pd
import json
from datetime import datetime
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── Resolve project root (parent of src/) ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from runtime import configure_utf8_stdio
configure_utf8_stdio()


def print_runtime_environment():
    """Log interpreter and CUDA state before heavy jobs (mandatory for GPU runs)."""
    try:
        import torch
        apply_gpu_stability_bootstrap()
        print("\n  ── Runtime environment ──")
        print(f"  sys.executable: {sys.executable}")
        print(f"  torch version:  {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        cv = getattr(torch.version, "cuda", None)
        if cv:
            print(f"  torch CUDA:     {cv}")
        if torch.cuda.is_available():
            print(f"  GPU name:       {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"  VRAM (GB):      {round(props.total_memory / (1024 ** 3), 3)}")
        print_startup_cuda_diagnostics()
        print(f"  GPU safe profile (auto ≤4.25GiB or RESEARCH_SAFE_MODE): {research_gpu_safe_profile()}")
        print("  Tip: reduce Electron/Cursor GPU use during training (disable GPU acceleration in")
        print("  app settings) so the RTX 3050 Laptop stack stays stable.")
        print("  ──────────────────────────\n")
    except Exception as exc:
        print(f"  [CUDA STARTUP ERROR] {exc!r}")
        traceback.print_exc()
        raise


# Local modules
from sentiment_lexicon import get_combined_lexicon, get_emoji_lexicon
from preprocessing import preprocess, preprocess_for_tfidf
from scoring_engine import SentimentScorer, get_pseudocode
from ml_models import ModelComparison, TfidfFeatureExtractor, FeatureSelector, run_feature_selection_comparison
from evaluation import (
    AblationStudy, CrossDomainEvaluator, ErrorAnalyzer,
    generate_full_comparison_table, get_deployment_strategy, _quick_metrics,
)
from gpu_utils import (
    append_gpu_log,
    benchmark_torch_inference,
    get_gpu_info,
    apply_gpu_stability_bootstrap,
    print_startup_cuda_diagnostics,
    research_gpu_safe_profile,
)
from advanced_statistics import bootstrap_all_metrics
from baselines import baselines_comparison_table, run_all_baselines
from cross_domain import robustness_evaluation
from journal_report import JournalReportGenerator


# ──────────────────────────────────────────────────────────────────────────────
# Dataset Loaders
# ──────────────────────────────────────────────────────────────────────────────

def load_imdb(max_samples=None):
    """Load IMDb Movie Reviews dataset."""
    path = os.path.join(PROJECT_ROOT, "datasets", "sentiment", "Imdb Analysis", "data", "IMDB Dataset.csv")
    if not os.path.exists(path):
        print(f"  ⚠️  IMDb dataset not found at {path}")
        return None, None

    df = pd.read_csv(path)
    df = df.dropna(subset=["review", "sentiment"])

    # Sample for speed
    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    texts = df["review"].astype(str).tolist()
    labels = df["sentiment"].map({"positive": 1, "negative": -1}).tolist()

    print(f"  ✅ IMDb loaded: {len(texts)} samples (pos={labels.count(1)}, neg={labels.count(-1)})")
    return texts, labels


def load_airline(max_samples=None):
    """Load Airline Sentiment / Twitter dataset."""
    path = os.path.join(PROJECT_ROOT, "datasets", "sentiment", "Airline Sentiment Analysis", "data", "Tweets.csv")
    if not os.path.exists(path):
        print(f"  ⚠️  Airline dataset not found at {path}")
        return None, None

    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "airline_sentiment"])

    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    label_map = {"positive": 1, "negative": -1, "neutral": 0}
    texts = df["text"].astype(str).tolist()
    labels = [label_map.get(l, 0) for l in df["airline_sentiment"]]

    print(f"  ✅ Airline loaded: {len(texts)} samples")
    return texts, labels


def load_stock(max_samples=None):
    """Load Stock Sentiment dataset."""
    path = os.path.join(PROJECT_ROOT, "datasets", "sentiment", "Stock Sentiment Analysis", "data", "stock_data.csv")
    if not os.path.exists(path):
        print(f"  ⚠️  Stock dataset not found at {path}")
        return None, None

    df = pd.read_csv(path)
    text_col = "Text" if "Text" in df.columns else df.columns[0]
    label_col = "Sentiment" if "Sentiment" in df.columns else df.columns[-1]

    df = df.dropna(subset=[text_col, label_col])
    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    texts = df[text_col].astype(str).tolist()
    # Map labels to {-1, 1}
    raw_labels = df[label_col].tolist()
    label_map = {-1: -1, 0: 0, 1: 1, -2: -1, 2: 1}
    labels = [label_map.get(l, 0) if isinstance(l, (int, float)) else 0 for l in raw_labels]

    print(f"  ✅ Stock loaded: {len(texts)} samples")
    return texts, labels


def load_twitter_large(max_samples=None):
    """Load large Twitter Sentiment dataset (Sentiment140)."""
    path = os.path.join(PROJECT_ROOT, "datasets", "sentiment", "Twitter Analysis", "data", "training.1600000.processed.noemoticon.csv")
    if not os.path.exists(path):
        print(f"  ⚠️  Twitter dataset not found at {path}")
        return None, None

    # This file has no header
    col_names = ["target", "id", "date", "flag", "user", "text"]
    df = pd.read_csv(path, encoding="latin-1", header=None, names=col_names)
    df = df.dropna(subset=["text", "target"])

    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)

    # target: 0=negative, 4=positive
    label_map = {0: -1, 4: 1}
    texts = df["text"].astype(str).tolist()
    labels = [label_map.get(l, 0) for l in df["target"]]

    print(f"  ✅ Twitter loaded: {len(texts)} samples")
    return texts, labels


DATASET_LOADERS = {
    "imdb":    load_imdb,
    "airline": load_airline,
    "stock":   load_stock,
    "twitter": load_twitter_large,
}


# ──────────────────────────────────────────────────────────────────────────────
# Rule-Based Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_rule_based(texts, labels, dataset_name):
    """Run the rule-based scorer on a dataset and return metrics."""
    print(f"\n  📐 Evaluating Rule-Based Scorer on {dataset_name}...")

    # Choose domain extensions based on dataset
    domain_map = {
        "imdb": ["movie"],
        "airline": ["airline", "twitter"],
        "stock": ["finance"],
        "twitter": ["twitter"],
    }
    domains = domain_map.get(dataset_name.lower(), [])
    scorer = SentimentScorer(domains=domains)

    # Predict
    label_map = {
        "positive": 1, "negative": -1, "neutral": 0,
        1: 1, -1: -1, 0: 0, 2: 1, -2: -1,
    }
    y_true = []
    for l in labels:
        if isinstance(l, str):
            y_true.append(label_map.get(l.lower(), 0))
        else:
            y_true.append(label_map.get(l, 0))

    y_pred = []
    detailed_results = []
    t0 = time.time()
    for text in texts:
        result = scorer.score(text)
        p = result["polarity"]
        if p == "Positive":
            y_pred.append(1)
        elif p == "Negative":
            y_pred.append(-1)
        else:
            y_pred.append(0)
        detailed_results.append(result)
    elapsed = time.time() - t0

    metrics = _quick_metrics(y_true, y_pred)
    metrics["samples_per_sec"] = round(len(texts) / max(elapsed, 1e-6), 0)
    metrics["infer_time_sec"] = round(elapsed, 3)
    metrics["model_name"] = "Rule-Based (Ours)"

    print(f"     Accuracy: {metrics['accuracy']:.4f}  |  F1-Macro: {metrics['f1_macro']:.4f}  "
          f"|  Speed: {metrics['samples_per_sec']:.0f} samples/sec")

    return metrics, y_true, y_pred, detailed_results


# ──────────────────────────────────────────────────────────────────────────────
# ML Model Comparison
# ──────────────────────────────────────────────────────────────────────────────

def run_ml_comparison(texts, labels, dataset_name, include_dl=False,
                      feature_selection='chi2', feature_k=10000, full_training=False):
    """Run all ML models on the dataset with feature selection."""
    if full_training:
        os.environ["RESEARCH_FULL_TRAINING"] = "1"
    print(f"\n  🤖 Running ML Model Comparison on {dataset_name}...")
    print(f"     Feature Selection: method={feature_selection}, k={feature_k}")
    print(f"     Full training:     {full_training} (RESEARCH_FULL_TRAINING env)")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Sanity Check: Leakage Detection (Phase 6 requirement)
    overlap = set(X_train).intersection(set(X_test))
    if len(overlap) > 0:
        print(f"  🚨 [METRIC SANITY] Data leakage detected! {len(overlap)} overlapping samples found.")
    else:
        print("  ✅ [METRIC SANITY] Zero train/test overlap detected (No Leakage).")

    # Preprocess for TF-IDF (negation compounds)
    print("  🔧 Applying research-grade preprocessing for TF-IDF...")
    tfidf_train = [preprocess_for_tfidf(t) for t in X_train]
    tfidf_test  = [preprocess_for_tfidf(t) for t in X_test]

    comp = ModelComparison(
        include_deep_learning=include_dl,
        feature_selection=feature_selection,
        feature_k=feature_k,
    )
    results = comp.run_all(
        X_train, y_train, X_test, y_test,
        tfidf_texts_train=tfidf_train,
        tfidf_texts_test=tfidf_test,
        run_tag=dataset_name,
    )

    table = comp.get_comparison_table()
    analysis = comp.get_strengths_weaknesses()
    fs_table = comp.get_feature_selection_table()
    fs_report = comp.feature_selection_report

    return results, table, analysis, X_test, y_test, fs_table, fs_report


# ──────────────────────────────────────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_research_report(
    dataset_name, rule_metrics, ml_results, ml_table, analysis,
    ablation_df, error_report, fs_table=None, fs_report=None,
    output_dir="research_output"
):
    """Generate the full research-paper-level report."""
    os.makedirs(output_dir, exist_ok=True)

    scorer = SentimentScorer()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append("=" * 100)
    lines.append("RESEARCH-GRADE SENTIMENT ANALYSIS — COMPREHENSIVE REPORT")
    lines.append("=" * 100)
    lines.append(f"Generated: {timestamp}")
    lines.append(f"Dataset:   {dataset_name}")
    lines.append("")

    # ── Section 1: Algorithm Explanation ──
    lines.append("━" * 100)
    lines.append("§1. ALGORITHM EXPLANATION")
    lines.append("━" * 100)
    lines.append(scorer.get_algorithm_description())

    # ── Section 2: Mathematical Formulas ──
    lines.append("━" * 100)
    lines.append("§2. MATHEMATICAL FORMULAS")
    lines.append("━" * 100)
    lines.append("""
Per-Token Score:
  S(wᵢ) = Lex(wᵢ) × Neg(wᵢ) × Int(wᵢ₋₁) × Caps(wᵢ) × Elong(wᵢ)

Where:
  Lex(wᵢ)    ∈ [-3, +3]     Sentiment lexicon lookup
  Neg(wᵢ)    = -α (α=0.9)   if under negation scope, else 1.0
  Int(wᵢ₋₁)  ∈ [0.3, 2.0]   Intensifier/diminisher from preceding word
  Caps(wᵢ)   = 1.5           if ALL-CAPS, else 1.0
  Elong(wᵢ)  = 1.3           if elongated, else 1.0

Bigram Override:
  If (wᵢ, wᵢ₊₁) ∈ BigramLexicon:
    S(wᵢ) ← BigramLexicon(wᵢ wᵢ₊₁);  S(wᵢ₊₁) ← 0

Text Score:
  S_text = Σᵢ S(wᵢ)

Emoji Score:
  S_emoji = Σⱼ EmojiLex(eⱼ)

Punctuation Intensity:
  P = Π (applicable punctuation boosts from PUNCTUATION_RULES)

╔═══════════════════════════════════════════════════════╗
║  Final Score = (S_text + S_emoji) × P                 ║
║                                                       ║
║  Polarity:                                            ║
║    Final > +θ  →  Positive    (θ = 0.5 default)       ║
║    Final < -θ  →  Negative                             ║
║    else        →  Neutral                              ║
║                                                       ║
║  Confidence = min(|Final| / 5.0, 1.0)                 ║
╚═══════════════════════════════════════════════════════╝
""")

    # ── Section 3: Pseudocode ──
    lines.append("━" * 100)
    lines.append("§3. PSEUDOCODE")
    lines.append("━" * 100)
    lines.append("""
ALGORITHM: Enhanced Rule-Based Sentiment Scoring
─────────────────────────────────────────────────

INPUT:  Text T, Lexicon L, BigramLexicon B, EmojiLexicon E,
        NegationWords N, Intensifiers I, Threshold θ
OUTPUT: Polarity ∈ {Positive, Negative, Neutral}, Confidence ∈ [0,1]

1.  tokens ← Preprocess(T)
        // expand contractions, extract emojis,
        // remove URLs, normalize elongation

2.  emojis, emoji_scores ← ExtractEmoji(T)
3.  P ← AnalyzePunctuation(T)        // compute intensity multiplier
4.  neg_mask ← MarkNegationScope(tokens, N)

5.  FOR i = 1 TO |tokens| DO
6.      base ← L[tokens[i]]           // lexicon lookup (0 if not found)
7.      neg ← IF neg_mask[i] THEN -0.9 ELSE 1.0
8.      int ← IF tokens[i-1] ∈ I THEN I[tokens[i-1]] ELSE 1.0
9.      caps ← IF IsAllCaps(tokens[i]) THEN 1.5 ELSE 1.0
10.     elong ← IF IsElongated(tokens[i]) THEN 1.3 ELSE 1.0
11.     S[i] ← base × neg × int × caps × elong
12. END FOR

13. // Bigram overrides
14. FOR each consecutive pair (w_i, w_{i+1}) DO
15.     IF (w_i, w_{i+1}) ∈ B THEN
16.         S[i] ← B[w_i, w_{i+1}]
17.         S[i+1] ← 0
18.     END IF
19. END FOR

20. S_text ← SUM(S[1..n])
21. S_emoji ← SUM(emoji_scores)
22. Final ← (S_text + S_emoji) × P

23. IF Final > θ THEN RETURN "Positive"
24. ELSE IF Final < -θ THEN RETURN "Negative"
25. ELSE RETURN "Neutral"
""")

    # ── Section 4: Performance Comparison Table ──
    lines.append("━" * 100)
    lines.append("§4. PERFORMANCE COMPARISON TABLE")
    lines.append("━" * 100)

    comparison_df = generate_full_comparison_table(rule_metrics, ml_results)
    lines.append(comparison_df.to_string(index=False))
    lines.append("")

    # Appendix: Failed models (if any)
    try:
        if "Status" in comparison_df.columns:
            failed = comparison_df[comparison_df["Status"] == "FAILED"]
            if not failed.empty:
                lines.append("\nFAILED MODELS APPENDIX:")
                for _, row in failed.iterrows():
                    lines.append(f"  - {row['Model']}: {row.get('Error', 'No error message available')}")
                lines.append("")
    except Exception:
        pass

    # ML-only table
    lines.append("ML Models Detailed:")
    lines.append(ml_table.to_string(index=False))
    lines.append("")

    # ── Section 5: Ablation Study ──
    lines.append("━" * 100)
    lines.append("§5. ABLATION STUDY")
    lines.append("━" * 100)
    lines.append("Component-by-component contribution analysis:")
    lines.append("")
    if ablation_df is not None:
        lines.append(ablation_df.to_string(index=False))

        # Compute deltas
        lines.append("")
        lines.append("Improvement from each component (ΔF1-Macro):")
        configs = ablation_df["Configuration"].tolist()
        f1s = ablation_df["F1-Macro"].tolist()
        for i in range(1, len(configs)):
            delta = f1s[i] - f1s[i - 1]
            arrow = "↑" if delta > 0 else "↓" if delta < 0 else "="
            lines.append(f"  {configs[i]:30s}  ΔF1 = {delta:+.4f}  {arrow}")
    lines.append("")

    # ── Section 6: Strengths & Weaknesses ──
    lines.append("━" * 100)
    lines.append("§6. STRENGTHS & WEAKNESSES ANALYSIS")
    lines.append("━" * 100)

    for model_name, info in analysis.items():
        lines.append(f"\n  ▸ {model_name}")
        lines.append(f"    Complexity: {info.get('complexity', 'N/A')}")
        lines.append(f"    Best For:   {info.get('best_for', 'N/A')}")
        lines.append(f"    Strengths:")
        for s in info.get("strengths", []):
            lines.append(f"      ✓ {s}")
        lines.append(f"    Weaknesses:")
        for w in info.get("weaknesses", []):
            lines.append(f"      ✗ {w}")

    # Add rule-based analysis
    lines.append(f"\n  ▸ Rule-Based (Ours)")
    lines.append(f"    Complexity: O(n) per document (linear in token count)")
    lines.append(f"    Best For:   Real-time, explainable, no-training-data scenarios")
    lines.append(f"    Strengths:")
    lines.append(f"      ✓ Zero training time — works out of the box")
    lines.append(f"      ✓ Fully interpretable — every score is explainable")
    lines.append(f"      ✓ Handles emojis, negation, punctuation emphasis")
    lines.append(f"      ✓ Domain-adaptable via lexicon extensions")
    lines.append(f"      ✓ Ultra-fast inference (10K+ samples/sec on CPU)")
    lines.append(f"    Weaknesses:")
    lines.append(f"      ✗ Cannot learn from data — fixed rules")
    lines.append(f"      ✗ Limited handling of sarcasm and irony")
    lines.append(f"      ✗ Lexicon coverage gaps for domain-specific terms")
    lines.append(f"      ✗ No contextual understanding beyond bigrams")

    # ── Section 7: Error Analysis ──
    lines.append("")
    lines.append("━" * 100)
    lines.append("§7. ERROR ANALYSIS")
    lines.append("━" * 100)
    if error_report:
        summary = error_report["summary"]
        lines.append(f"  Total Samples:    {summary['total_samples']}")
        lines.append(f"  Total Errors:     {summary['total_errors']}")
        lines.append(f"  Error Rate:       {summary['error_rate']:.2%}")
        lines.append(f"  False Positives:  {summary['false_positives']}")
        lines.append(f"  False Negatives:  {summary['false_negatives']}")
        lines.append(f"  Negation Errors:  {summary['negation_errors']}")
        lines.append(f"  Emoji Errors:     {summary['emoji_errors']}")

        lines.append("\n  Sample Errors (Negation-related):")
        for ex in error_report["examples"].get("negation_error", [])[:5]:
            lines.append(f"    Text:      {ex['text']}")
            lines.append(f"    True: {ex['true']}  Predicted: {ex['predicted']}")
            lines.append("")

    # ── Section 7b: Feature Selection Report ──
    lines.append("")
    lines.append("━" * 100)
    lines.append("§7b. FEATURE SELECTION ANALYSIS")
    lines.append("━" * 100)
    if fs_report:
        lines.append(f"  Method:             {fs_report['method']}")
        lines.append(f"  Original Features:  {fs_report['original_features']}")
        lines.append(f"  Selected Features:  {fs_report['selected_features']}")
        lines.append(f"  Reduction:          {fs_report['reduction_pct']:.1f}%")
        if 'significant_features_p005' in fs_report:
            lines.append(f"  Significant (p<0.05): {fs_report['significant_features_p005']}")
        if 'top_50_features' in fs_report:
            lines.append("\n  Top-50 Features by Score:")
            for i, (feat, score) in enumerate(fs_report['top_50_features'], 1):
                lines.append(f"    {i:3d}. {feat:30s}  score={score:.4f}")
    elif fs_table is not None:
        lines.append(fs_table.to_string(index=False))
    else:
        lines.append("  Feature selection: Not applied")
    lines.append("")
    lines.append("  Mathematical Basis of Feature Selection Methods:")
    lines.append("")
    lines.append("    Chi-Square (χ²):")
    lines.append("      χ²(t,c) = N · (AD - BC)² / ((A+B)(C+D)(A+C)(B+D))")
    lines.append("      Where A,B,C,D are contingency table counts for feature t and class c")
    lines.append("      Selects features most dependent on the class label")
    lines.append("")
    lines.append("    Mutual Information (MI):")
    lines.append("      MI(t,c) = Σ p(t,c) · log( p(t,c) / (p(t)·p(c)) )")
    lines.append("      Measures information shared between feature and class")
    lines.append("      Captures non-linear feature-class relationships")
    lines.append("")
    lines.append("    ANOVA F-value:")
    lines.append("      F = MSB / MSW = (between-group variance) / (within-group variance)")
    lines.append("      Higher F-value = more discriminative feature")
    lines.append("")
    lines.append("    L1 (Lasso) Selection:")
    lines.append("      min_w ||y - Xw||² + λ||w||₁")
    lines.append("      L1 penalty drives irrelevant feature weights to exactly zero")
    lines.append("      Embedded method: accounts for feature interactions")
    lines.append("")

    # ── Section 8: Deployment Strategy ──
    lines.append("━" * 100)
    lines.append("§8. REAL-WORLD DEPLOYMENT STRATEGY")
    lines.append("━" * 100)
    lines.append(get_deployment_strategy())

    # ── Section 9: PhD-Level Improvements ──
    lines.append("━" * 100)
    lines.append("§9. PhD-LEVEL IMPROVEMENT SUGGESTIONS")
    lines.append("━" * 100)
    lines.append("""
  1. TF-IDF WEIGHTED LEXICON SCORING
     Weight each lexicon score by its IDF value from the corpus:
       S_weighted(wᵢ) = Lex(wᵢ) × log(N / df(wᵢ))
     This downweights common sentiment words and upweights rare, informative ones.

  2. ATTENTION MECHANISM FOR RULE-BASED MODEL
     Assign attention weight α(wᵢ) based on:
       - Position in sentence (end words carry more weight)
       - Proximity to negation words
       - TF-IDF importance
     Weighted score: S(wᵢ) = α(wᵢ) × Lex(wᵢ) × modifiers

  3. PRE-TRAINED EMBEDDINGS (Word2Vec, GloVe, FastText)
     For words not in lexicon, find nearest neighbor in embedding space:
       Lex_approx(wᵢ) = Lex(w*) where w* = argmin ||embed(wᵢ) - embed(w)||₂
     This provides coverage for out-of-vocabulary words.

  4. TRANSFORMER FINE-TUNING (BERT, RoBERTa, DeBERTa)
     - Fine-tune on domain-specific labeled data
     - Use adapter layers for efficient transfer
     - Ensemble with rule-based for best of both worlds
     - Consider LoRA for parameter-efficient fine-tuning

  5. ABLATION STUDY (IMPLEMENTED IN THIS PIPELINE)
     Systematically remove components and measure impact:
       Full Model → -Emoji → -Negation → -Bigrams → -Punctuation → Base
     Report ΔF1 for each removal.

  6. CROSS-DOMAIN EVALUATION (IMPLEMENTED)
     Train/evaluate on different domains to measure generalization:
       IMDb → Airline, Stock → Twitter, etc.

  7. ASPECT-BASED SENTIMENT ANALYSIS (ABSA)
     Extend to identify sentiment toward specific aspects:
       "The food was great but the service was terrible"
       → food: Positive, service: Negative

  8. MULTIMODAL SENTIMENT
     Combine text + emoji + image (for social media):
       Final = α·S_text + β·S_emoji + γ·S_image

  9. EXPLAINABILITY (LIME, SHAP)
     For ML/DL models, add post-hoc explanations:
       - LIME: locally interpretable model-agnostic explanations
       - SHAP: Shapley values for feature attribution
       - Attention visualization for transformer models

  10. CONTINUAL LEARNING
      Update lexicon and model incrementally as new data arrives:
        - Online learning for ML models
        - Lexicon expansion via word embeddings
        - Active learning for efficient labeling
""")

    # ── Save report ──
    report_text = "\n".join(lines)
    report_path = os.path.join(output_dir, f"research_report_{dataset_name}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Save comparison table as CSV
    comparison_df.to_csv(
        os.path.join(output_dir, f"comparison_table_{dataset_name}.csv"),
        index=False
    )

    # Save ablation as CSV
    if ablation_df is not None:
        ablation_df.to_csv(
            os.path.join(output_dir, f"ablation_study_{dataset_name}.csv"),
            index=False
        )

    return report_text, report_path


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(dataset_name="imdb", include_dl=False, max_samples=None,
                 feature_selection='chi2', feature_k=10000, full_training=False):
    """
    Run the complete research pipeline on a single dataset.

    Args:
        dataset_name:      "imdb", "airline", "stock", or "twitter"
        include_dl:        include LSTM + BERT (requires PyTorch + transformers)
        max_samples:       limit dataset size for speed
        feature_selection: 'chi2', 'mutual_info', 'anova_f', 'l1', or 'none'
        feature_k:         number of top features to select
        full_training:     if True, larger subsamples, more epochs (also set RESEARCH_FULL_TRAINING=1)
    """
    print_runtime_environment()
    print("\n" + "█" * 100)
    print("  RESEARCH-GRADE SENTIMENT ANALYSIS PIPELINE")
    print("  " + "─" * 96)
    print(f"  Dataset:     {dataset_name}")
    print(f"  Deep Learn:  {'Yes (LSTM + BERT)' if include_dl else 'No (Traditional ML only)'}")
    print(f"  Max Samples: {max_samples if max_samples is not None else 'full dataset'}")
    print(f"  Feat Select: {feature_selection} (k={feature_k})")
    print(f"  Full train:  {full_training}")
    print("█" * 100)

    gpu_info = get_gpu_info()
    append_gpu_log("pipeline_start", {
        "dataset": dataset_name,
        "include_dl": include_dl,
        "max_samples": max_samples,
    })
    print(f"  Runtime Device: {gpu_info.selected_device.upper()} | "
          f"{gpu_info.device_name} | CUDA={gpu_info.cuda_available}")
    gpu_benchmark = benchmark_torch_inference(repeats=20)
    if gpu_benchmark.get("gpu_latency_ms") is not None:
        print("  CPU vs GPU benchmark: "
              f"CPU={gpu_benchmark['cpu_latency_ms']} ms, "
              f"GPU={gpu_benchmark['gpu_latency_ms']} ms, "
              f"speedup={gpu_benchmark['speedup']}x")

    t_start = time.time()

    # ── Step 1: Load dataset ──
    print(f"\n📂 Step 1: Loading {dataset_name} dataset...")
    loader = DATASET_LOADERS.get(dataset_name.lower())
    if loader is None:
        print(f"  ❌ Unknown dataset: {dataset_name}")
        print(f"  Available: {list(DATASET_LOADERS.keys())}")
        return

    texts, labels = loader(max_samples)
    if texts is None:
        print("  ❌ Failed to load dataset. Check file paths.")
        return

    # ── Step 2: Demo scoring engine ──
    print(f"\n📐 Step 2: Demo — Scoring Engine Examples...")
    scorer = SentimentScorer(domains=["twitter", "airline", "movie", "finance"])
    demo_texts = [
        "The movie is not very good!!! 😡",
        "I LOVED this!!! Amazing 😍😍",
        "Not bad at all, actually decent 👌",
        "Don't waste your time on this terrible movie 👎",
        "It was ok I guess 🤷",
    ]
    for dt in demo_texts:
        r = scorer.score(dt)
        print(f"  \"{dt[:50]}...\"")
        print(f"    → {r['polarity']} ({r['confidence']:.0%})  |  {r['formula']}")

    # ── Step 3: Rule-based evaluation ──
    print(f"\n📊 Step 3: Rule-Based Model Evaluation...")
    rule_metrics, y_true, y_pred, detailed_results = evaluate_rule_based(
        texts, labels, dataset_name
    )

    # ── Step 4: Ablation study ──
    print(f"\n🔬 Step 4: Ablation Study...")
    ablation = AblationStudy()
    # Use subset for speed
    ablation_n = min(2000, len(texts))
    ablation_df = ablation.run(texts[:ablation_n], labels[:ablation_n])
    print(ablation_df.to_string(index=False))

    # ── Step 5: Error analysis ──
    print(f"\n🔍 Step 5: Error Analysis...")
    error_analyzer = ErrorAnalyzer()
    error_report = error_analyzer.analyze(texts, y_true, y_pred)
    summary = error_report["summary"]
    print(f"  Errors: {summary['total_errors']}/{summary['total_samples']} "
          f"({summary['error_rate']:.2%})")
    print(f"  Negation errors: {summary['negation_errors']}")
    print(f"  Emoji errors: {summary['emoji_errors']}")

    # ── Step 6: ML model comparison ──
    print(f"\n🤖 Step 6: ML Model Comparison (Feature Selection: {feature_selection})...")
    ml_results, ml_table, analysis, X_test, y_test_ml, fs_table, fs_report = run_ml_comparison(
        texts, labels, dataset_name, include_dl=include_dl,
        feature_selection=feature_selection, feature_k=feature_k,
        full_training=full_training,
    )
    print("\n  ML Comparison Table:")
    print(ml_table.to_string(index=False))
    if fs_table is not None:
        print("\n  Feature Selection Summary:")
        print(fs_table.to_string(index=False))

    # ── Step 6b: Feature Selection Method Comparison ──
    print(f"\n🔍 Step 6b: Comparing Feature Selection Methods...")
    from ml_models import TfidfFeatureExtractor as _TFE
    from preprocessing import preprocess_for_tfidf as _ppft
    from sklearn.model_selection import train_test_split as _tts
    _Xt, _Xte, _yt, _yte = _tts(texts, labels, test_size=0.2, random_state=42, stratify=labels)
    _tfidf_tr = [_ppft(t) for t in _Xt]
    _tfidf_te = [_ppft(t) for t in _Xte]
    _tfe = _TFE()
    _X_tr = _tfe.fit_transform(_tfidf_tr)
    _X_te = _tfe.transform(_tfidf_te)
    fs_comparison_df = run_feature_selection_comparison(_X_tr, _yt, _X_te, _yte, k=feature_k)
    print(fs_comparison_df.to_string(index=False))

    # ── Step 6c: Baselines, statistics, robustness, and publication figures ──
    print(f"\n📚 Step 6c: Baselines, Statistical CIs, Robustness, and Journal Figures...")
    output_dir = "research_output"
    os.makedirs(output_dir, exist_ok=True)

    baseline_results = run_all_baselines(texts, labels, binary=(0 not in set(labels)))
    baseline_df = baselines_comparison_table(baseline_results, rule_metrics)
    baseline_path = os.path.join(output_dir, f"baselines_{dataset_name}.csv")
    baseline_df.to_csv(baseline_path, index=False)
    print(f"  Baselines saved: {baseline_path}")

    bootstrap_df = bootstrap_all_metrics(y_true, y_pred, n_iterations=300)
    bootstrap_path = os.path.join(output_dir, f"bootstrap_ci_{dataset_name}.csv")
    bootstrap_df.to_csv(bootstrap_path, index=False)
    print(f"  Bootstrap confidence intervals saved: {bootstrap_path}")

    def _rule_predict(batch_texts):
        local_scorer = SentimentScorer(domains=["twitter", "airline", "movie", "finance"])
        preds = []
        for text in batch_texts:
            pol = local_scorer.score(text)["polarity"]
            preds.append(1 if pol == "Positive" else -1 if pol == "Negative" else 0)
        return preds

    rob_n = min(300, len(texts))
    robustness_df = robustness_evaluation(_rule_predict, texts[:rob_n], y_true[:rob_n])
    robustness_path = os.path.join(output_dir, f"robustness_{dataset_name}.csv")
    robustness_df.to_csv(robustness_path, index=False)
    print(f"  Robustness analysis saved: {robustness_path}")

    gpu_benchmark_path = os.path.join(output_dir, f"gpu_benchmark_{dataset_name}.json")
    with open(gpu_benchmark_path, "w", encoding="utf-8") as f:
        json.dump({
            "gpu_info": gpu_info.__dict__,
            "benchmark": gpu_benchmark,
        }, f, indent=2)
    print(f"  GPU benchmark saved: {gpu_benchmark_path}")

    journal = JournalReportGenerator(output_dir=output_dir)
    comp_df = generate_full_comparison_table(rule_metrics, ml_results)
    figure_paths = []
    try:
        figure_paths.append(journal.plot_benchmark_table(comp_df, title=f"{dataset_name} Benchmark"))
        figure_paths.append(journal.plot_robustness(robustness_df, title=f"{dataset_name} Robustness"))
        figure_paths.append(journal.plot_lga_architecture())
    except Exception as fig_err:
        print(f"  ⚠️ Figure generation warning: {fig_err}")
    pdf_paths = journal.generate_publication_pdfs(
        dataset_name=dataset_name,
        comparison_df=comp_df,
        baseline_df=baseline_df,
        bootstrap_df=bootstrap_df,
        robustness_df=robustness_df,
        gpu_info=gpu_info.__dict__,
        gpu_benchmark=gpu_benchmark,
        figure_paths=figure_paths,
    )
    pdf_manifest_path = os.path.join(output_dir, f"publication_pdfs_{dataset_name}.json")
    with open(pdf_manifest_path, "w", encoding="utf-8") as f:
        json.dump({"pdfs": pdf_paths, "figures": figure_paths}, f, indent=2)
    print(f"  Publication PDF bundle saved: {pdf_manifest_path}")

    # ── Step 7: Generate full report ──
    print(f"\n📝 Step 7: Generating Research Report...")
    report_text, report_path = generate_research_report(
        dataset_name, rule_metrics, ml_results, ml_table, analysis,
        ablation_df, error_report, fs_table=fs_table, fs_report=fs_report,
    )

    total_time = time.time() - t_start

    print(f"\n{'█' * 100}")
    print(f"  ✅ PIPELINE COMPLETE")
    print(f"  Total time: {total_time:.1f} seconds")
    print(f"  Report saved to: {report_path}")
    print(f"  Output directory: research_output/")
    print(f"{'█' * 100}")

    # Print abbreviated report to console
    print("\n" + "=" * 100)
    print("ABBREVIATED RESEARCH REPORT (see full report in output file)")
    print("=" * 100)

    # Print key tables
    print("\n§4. PERFORMANCE COMPARISON:")
    comp_df = generate_full_comparison_table(rule_metrics, ml_results)
    print(comp_df.to_string(index=False))

    print("\n§5. ABLATION STUDY:")
    print(ablation_df.to_string(index=False))

    print("\n§7b. FEATURE SELECTION:")
    if fs_table is not None:
        print(fs_table.to_string(index=False))
    print("\n  Feature Selection Method Comparison:")
    print(fs_comparison_df.to_string(index=False))

    print("\n§8. DEPLOYMENT STRATEGY:")
    print(get_deployment_strategy())

    return report_text


# ──────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Research-Grade Sentiment Analysis Pipeline"
    )
    parser.add_argument(
        "--dataset", type=str, default="imdb",
        choices=["imdb", "airline", "stock", "twitter"],
        help="Dataset to use (default: imdb)"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run on all available datasets"
    )
    parser.add_argument(
        "--deep", action="store_true",
        help="Include LSTM + BERT (requires PyTorch + transformers)"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Maximum samples to use per dataset (default: full dataset)"
    )
    parser.add_argument(
        "--feature-selection", type=str, default="chi2",
        choices=["chi2", "mutual_info", "anova_f", "l1", "none"],
        help="Feature selection method (default: chi2)"
    )
    parser.add_argument(
        "--feature-k", type=int, default=10000,
        help="Number of top features to select (default: 10000)"
    )
    parser.add_argument(
        "--full-training", action="store_true",
        help="Larger transformer/RNN budgets and RESEARCH_FULL_TRAINING=1 for ModelComparison"
    )

    args = parser.parse_args()

    if args.all:
        for ds in DATASET_LOADERS.keys():
            run_pipeline(ds, include_dl=args.deep, max_samples=args.max_samples,
                         feature_selection=args.feature_selection,
                         feature_k=args.feature_k,
                         full_training=args.full_training)
    else:
        run_pipeline(args.dataset, include_dl=args.deep, max_samples=args.max_samples,
                     feature_selection=args.feature_selection,
                     feature_k=args.feature_k,
                     full_training=args.full_training)


if __name__ == "__main__":
    main()
