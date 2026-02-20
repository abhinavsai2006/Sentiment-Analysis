"""
================================================================================
RESEARCH BRIDGE — IMDb Analysis
================================================================================
Bridges the per-folder models to the root-level research-grade modules.

Provides:
  - advanced_preprocess_text():  Full negation + emoji + punctuation + caps + elongation
  - advanced_preprocess_for_tfidf():  NOT_ compound tokens for TF-IDF
  - SentimentScorer:  Rule-based scoring engine
  - run_ablation():  Ablation study on dataset
  - DATASET_DOMAIN:  Domain lexicon extensions for this dataset

All features from the research pipeline are available to every model in this folder.
================================================================================
"""

import sys
import os

# Add parent directory to path so we can import root-level research modules
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

# ── Import research-grade modules ──
from research_sentiment_lexicon import (
    get_combined_lexicon, get_emoji_lexicon, get_negation_config,
    get_intensity_config, UNIGRAM_LEXICON, BIGRAM_LEXICON,
    EMOJI_LEXICON, NEGATION_WORDS, NEGATION_SCOPE_TERMINATORS,
    NEGATION_SCOPE_WINDOW, NEGATION_DAMPING_FACTOR,
    INTENSIFIERS, DIMINISHERS, PUNCTUATION_RULES,
    DOMAIN_TWITTER, DOMAIN_FINANCE, DOMAIN_MOVIE_REVIEW,
)

from research_preprocessing import (
    preprocess as _research_preprocess,
    preprocess_for_tfidf as _research_preprocess_for_tfidf,
    expand_contractions, extract_emojis, analyze_punctuation,
    detect_caps_and_elongation, mark_negation_scope,
    build_negation_compound_text, PreprocessedResult,
)

from research_scoring_engine import SentimentScorer, get_pseudocode

from research_evaluation import (
    AblationStudy, CrossDomainEvaluator, ErrorAnalyzer,
    generate_full_comparison_table, get_deployment_strategy, _quick_metrics,
)

from research_ml_models import FeatureSelector, run_feature_selection_comparison as _run_fs_comparison

# ── Dataset-specific configuration ──
DATASET_NAME = "imdb"
DATASET_DOMAIN = ["movie"]


# ──────────────────────────────────────────────────────────────────────────────
# Advanced Preprocessing Functions (drop-in replacements)
# ──────────────────────────────────────────────────────────────────────────────

def advanced_preprocess_text(text):
    """
    Research-grade preprocessing for sentiment analysis.
    
    Drop-in replacement for the old preprocess_text() function.
    
    Pipeline:
      1. Contraction expansion ("can't" -> "can not")
      2. Emoji extraction & scoring
      3. Punctuation emphasis analysis (!!!, ?!, ...)
      4. URL / mention / hashtag removal
      5. ALL-CAPS detection (AMAZING -> x1.5)
      6. Elongation normalization (soooo -> so, x1.3)
      7. Negation scope marking (4-token window)
      8. NOT_ compound tokens for TF-IDF
      9. Bigram construction
    
    Returns:
        str: Preprocessed text with NOT_ compounds for TF-IDF compatibility
    """
    result = _research_preprocess(text)
    return result.negation_compound_text


def advanced_preprocess_for_tfidf(text):
    """
    Lightweight preprocessor returning negation-aware text for TF-IDF.
    Identical to advanced_preprocess_text but explicitly named.
    """
    return _research_preprocess_for_tfidf(text)


def advanced_preprocess_full(text):
    """
    Full preprocessing returning the complete PreprocessedResult namedtuple.
    
    Returns:
        PreprocessedResult with fields:
          - tokens, bigrams, emoji_scores, total_emoji_score,
          - negation_mask, caps_mask, elongation_mask,
          - punctuation_intensity, negation_compound_text, etc.
    """
    return _research_preprocess(text)


# ──────────────────────────────────────────────────────────────────────────────
# Rule-Based Scoring (for comparison with ML models)
# ──────────────────────────────────────────────────────────────────────────────

def get_scorer():
    """Get a SentimentScorer configured for this dataset's domain."""
    return SentimentScorer(domains=DATASET_DOMAIN)


def rule_based_predict(texts):
    """
    Predict sentiment using the rule-based scorer.
    
    Args:
        texts: list of raw text strings
    
    Returns:
        predictions: list of polarity labels (1, -1, or 0)
        detailed:    list of detailed scoring results
    """
    scorer = get_scorer()
    predictions = []
    detailed = []
    for text in texts:
        result = scorer.score(text)
        p = result["polarity"]
        if p == "Positive":
            predictions.append(1)
        elif p == "Negative":
            predictions.append(-1)
        else:
            predictions.append(0)
        detailed.append(result)
    return predictions, detailed


# ──────────────────────────────────────────────────────────────────────────────
# Ablation Study
# ──────────────────────────────────────────────────────────────────────────────

def run_ablation(texts, labels, max_samples=2000):
    """
    Run ablation study measuring contribution of each component:
      A) Base lexicon only
      B) + Negation handling
      C) + Bigram overrides
      D) + Emoji sentiment
      E) + Punctuation intensity
      F) + CAPS & Elongation (Full Model)
    
    Args:
        texts:  list of raw text strings
        labels: list of sentiment labels
        max_samples: limit for speed
    
    Returns:
        DataFrame with ablation results
    """
    ablation = AblationStudy()
    n = min(max_samples, len(texts))
    return ablation.run(texts[:n], labels[:n])


# ──────────────────────────────────────────────────────────────────────────────
# Error Analysis
# ──────────────────────────────────────────────────────────────────────────────

def run_error_analysis(texts, y_true, y_pred):
    """
    Analyze errors: false positives, false negatives, negation errors, emoji errors.
    """
    analyzer = ErrorAnalyzer()
    return analyzer.analyze(texts, y_true, y_pred)


# ──────────────────────────────────────────────────────────────────────────────
# Feature Selection
# ──────────────────────────────────────────────────────────────────────────────

def run_feature_selection(X_train, X_test, y_train, method='chi2', k=10000):
    """
    Apply feature selection on TF-IDF matrices.

    Args:
        X_train: sparse TF-IDF matrix (train)
        X_test:  sparse TF-IDF matrix (test)
        y_train: labels for training set
        method:  'chi2', 'mutual_info', 'anova_f', or 'l1'
        k:       number of top features to keep (capped at total features)

    Returns:
        X_train_fs, X_test_fs, selector (fitted FeatureSelector)
    """
    selector = FeatureSelector(method=method, k=k)
    X_train_fs = selector.fit_transform(X_train, y_train)
    X_test_fs = selector.transform(X_test)
    return X_train_fs, X_test_fs, selector


def get_feature_selection_report(selector, feature_names, top_n=20):
    """
    Generate a report dict from a fitted FeatureSelector.

    Args:
        selector:      fitted FeatureSelector instance
        feature_names: list/array of feature names from TF-IDF vectorizer
        top_n:         number of top features to include

    Returns:
        dict with 'method', 'k', 'n_selected', 'top_features' list of (name, score)
    """
    return selector.get_selection_report(feature_names, top_n=top_n)


def compare_feature_selection_methods(X_train, X_test, y_train, y_test,
                                      feature_names, k=10000):
    """
    Compare all feature selection methods (Chi2, MI, ANOVA-F, L1).

    Returns:
        results_df: DataFrame with method, n_features, accuracy, f1
    """
    return _run_fs_comparison(X_train, X_test, y_train, y_test,
                              feature_names, k=k)


# ──────────────────────────────────────────────────────────────────────────────
# Feature Info (for reporting)
# ──────────────────────────────────────────────────────────────────────────────

def get_preprocessing_info():
    """Return info about the advanced preprocessing features being used."""
    return {
        "negation_words_count": len(NEGATION_WORDS),
        "negation_scope_window": NEGATION_SCOPE_WINDOW,
        "negation_damping_factor": NEGATION_DAMPING_FACTOR,
        "unigram_lexicon_size": len(UNIGRAM_LEXICON),
        "bigram_lexicon_size": len(BIGRAM_LEXICON),
        "emoji_lexicon_size": len(EMOJI_LEXICON),
        "intensifiers_count": len(INTENSIFIERS),
        "diminishers_count": len(DIMINISHERS),
        "punctuation_rules": PUNCTUATION_RULES,
        "domain_extensions": DATASET_DOMAIN,
        "features": [
            "Contraction expansion (can't -> can not)",
            "Negation scope marking (4-token window, a=0.9)",
            "NOT_ compound tokens for TF-IDF",
            "Bigram/phrase scoring (60+ phrases)",
            "Emoji sentiment integration (70+ emojis)",
            "Punctuation intensity (! x1.2, !! x1.4, !!! x1.6)",
            "ALL-CAPS boost (x1.5)",
            "Elongation detection (soooo -> so, x1.3)",
            "Intensifiers/diminishers (very x1.5, somewhat x0.6)",
            "Domain-specific lexicon extensions",
        ],
    }


def print_preprocessing_report():
    """Print a summary of all advanced preprocessing features."""
    info = get_preprocessing_info()
    print("\n" + "=" * 70)
    print("ADVANCED PREPROCESSING FEATURES (Research-Grade)")
    print("=" * 70)
    print(f"  Negation words:      {info['negation_words_count']} words")
    print(f"  Negation scope:      {info['negation_scope_window']} tokens, a={info['negation_damping_factor']}")
    print(f"  Unigram lexicon:     {info['unigram_lexicon_size']} entries")
    print(f"  Bigram lexicon:      {info['bigram_lexicon_size']} entries")
    print(f"  Emoji lexicon:       {info['emoji_lexicon_size']} entries")
    print(f"  Intensifiers:        {info['intensifiers_count']} entries")
    print(f"  Diminishers:         {info['diminishers_count']} entries")
    print(f"  Domain extensions:   {info['domain_extensions']}")
    print(f"\n  Features enabled:")
    for f in info["features"]:
        print(f"    [OK] {f}")
    print("=" * 70)


# ──────────────────────────────────────────────────────────────────────────────
# Demo
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_preprocessing_report()
    
    # Demo scoring
    scorer = get_scorer()
    test_cases = [
        "The movie is not very good!!! 😡",
        "I LOVED this film!!! Absolutely amazing 😍😍",
        "wasn't bad, but could be better...",
        "This is the WORST movie I've EVER seen!!!!",
    ]
    
    print("\nDemo Scoring:")
    for text in test_cases:
        r = scorer.score(text)
        print(f"  \"{text}\"")
        print(f"    -> {r['polarity']} ({r['confidence']:.0%}) | {r['formula']}")
    
    # Demo preprocessing comparison
    print("\nPreprocessing Comparison:")
    sample = "The movie isn't very good!!! 😡 TERRIBLE"
    
    # Old-style (basic)
    import re
    old_result = re.sub(r'[^a-zA-Z\s]', '', sample.lower())
    print(f"  Old preprocessing: \"{old_result}\"")
    
    # New research-grade
    new_result = advanced_preprocess_text(sample)
    print(f"  New preprocessing: \"{new_result}\"")
    
    full = advanced_preprocess_full(sample)
    print(f"  Negation mask:     {full.negation_mask}")
    print(f"  CAPS mask:         {full.caps_mask}")
    print(f"  Emoji score:       {full.total_emoji_score:+.1f}")
    print(f"  Punct intensity:   {full.punctuation_intensity:.2f}")
