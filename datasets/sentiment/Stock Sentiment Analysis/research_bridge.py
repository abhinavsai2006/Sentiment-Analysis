"""
================================================================================
RESEARCH BRIDGE — Stock Sentiment Analysis
================================================================================
Bridges the per-folder models to the root-level research-grade modules.
Configured for Finance domain lexicon.
================================================================================
"""

import sys
import os

_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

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

DATASET_NAME = "stock"
DATASET_DOMAIN = ["finance"]


def advanced_preprocess_text(text):
    """Research-grade preprocessing with negation compounds for TF-IDF."""
    result = _research_preprocess(text)
    return result.negation_compound_text


def advanced_preprocess_for_tfidf(text):
    return _research_preprocess_for_tfidf(text)


def advanced_preprocess_full(text):
    return _research_preprocess(text)


def get_scorer():
    return SentimentScorer(domains=DATASET_DOMAIN)


def rule_based_predict(texts):
    scorer = get_scorer()
    predictions, detailed = [], []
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


def run_ablation(texts, labels, max_samples=2000):
    ablation = AblationStudy()
    n = min(max_samples, len(texts))
    return ablation.run(texts[:n], labels[:n])


def run_error_analysis(texts, y_true, y_pred):
    analyzer = ErrorAnalyzer()
    return analyzer.analyze(texts, y_true, y_pred)


# ──────────────────────────────────────────────────────────────────────────────
# Feature Selection
# ──────────────────────────────────────────────────────────────────────────────

def run_feature_selection(X_train, X_test, y_train, method='chi2', k=10000):
    """
    Apply feature selection on TF-IDF matrices.
    """
    selector = FeatureSelector(method=method, k=k)
    X_train_fs = selector.fit_transform(X_train, y_train)
    X_test_fs = selector.transform(X_test)
    return X_train_fs, X_test_fs, selector


def get_feature_selection_report(selector, feature_names, top_n=20):
    """Generate a report dict from a fitted FeatureSelector."""
    return selector.get_selection_report(feature_names, top_n=top_n)


def compare_feature_selection_methods(X_train, X_test, y_train, y_test,
                                      feature_names, k=10000):
    """Compare all feature selection methods (Chi2, MI, ANOVA-F, L1)."""
    return _run_fs_comparison(X_train, X_test, y_train, y_test,
                              feature_names, k=k)


def get_preprocessing_info():
    return {
        "negation_words_count": len(NEGATION_WORDS),
        "negation_scope_window": NEGATION_SCOPE_WINDOW,
        "negation_damping_factor": NEGATION_DAMPING_FACTOR,
        "unigram_lexicon_size": len(UNIGRAM_LEXICON),
        "bigram_lexicon_size": len(BIGRAM_LEXICON),
        "emoji_lexicon_size": len(EMOJI_LEXICON),
        "intensifiers_count": len(INTENSIFIERS),
        "diminishers_count": len(DIMINISHERS),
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
            "Domain-specific lexicon extensions (Finance)",
        ],
    }


def print_preprocessing_report():
    info = get_preprocessing_info()
    print("\n" + "=" * 70)
    print("ADVANCED PREPROCESSING FEATURES (Research-Grade)")
    print("=" * 70)
    for key in ["negation_words_count", "negation_scope_window", "negation_damping_factor",
                "unigram_lexicon_size", "bigram_lexicon_size", "emoji_lexicon_size",
                "intensifiers_count", "diminishers_count"]:
        print(f"  {key}: {info[key]}")
    print(f"  Domain extensions: {info['domain_extensions']}")
    for f in info["features"]:
        print(f"    [OK] {f}")
    print("=" * 70)


if __name__ == "__main__":
    print_preprocessing_report()
    scorer = get_scorer()
    for text in ["Stock is BULLISH!!! 📈", "Market crash incoming 📉", "not bearish at all"]:
        r = scorer.score(text)
        print(f"  \"{text}\" -> {r['polarity']} ({r['confidence']:.0%})")
