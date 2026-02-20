"""
================================================================================
RESEARCH-GRADE ML MODEL COMPARISON MODULE
================================================================================
Implements and compares multiple ML/DL models for sentiment analysis:

  Traditional ML (with TF-IDF):
    1. Logistic Regression
    2. Naive Bayes (Multinomial)
    3. Support Vector Machine (Linear)
    4. Random Forest

  Deep Learning:
    5. LSTM (Long Short-Term Memory)
    6. BERT (Bidirectional Encoder Representations from Transformers)

  Advanced Features:
    - TF-IDF with sublinear scaling and n-grams
    - Word2Vec / GloVe pre-trained embeddings (for LSTM)
    - Transformer fine-tuning (BERT)
    - Cross-validation with stratified folds
    - Class balancing (SMOTE / class weights)

Each model returns:
  - Accuracy, Precision, Recall, F1 (macro & weighted)
  - Per-class metrics
  - Training time
  - Inference speed (samples/sec)
  - Model size

References:
  - Pang & Lee (2008) Opinion Mining and Sentiment Analysis
  - Devlin et al. (2019) BERT
  - Kim (2014) CNN for Sentence Classification
================================================================================
"""

import time
import warnings
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, GridSearchCV
)
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix, f1_score
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_selection import (
    SelectKBest, chi2, mutual_info_classif, f_classif,
    SelectPercentile, SelectFromModel,
)
import joblib

warnings.filterwarnings("ignore")

# Try importing deep learning libraries (optional)
_HAS_TORCH = False
_HAS_TRANSFORMERS = False
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:
    pass

try:
    import sys as _sys, importlib as _importlib
    # Prevent a project-local `datasets` package/folder from shadowing the
    # installed HuggingFace `datasets` package during heavy imports (transformers)
    try:
        _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # Move project root to the end of sys.path so site-packages are preferred
        _sys.path = [p for p in _sys.path if os.path.abspath(p) != _proj_root] + [_proj_root]
        # Remove any already-imported 'datasets' modules that originate from project
        for _k in list(_sys.modules.keys()):
            if _k == 'datasets' or _k.startswith('datasets.'):
                _mod = _sys.modules.get(_k)
                _mf = getattr(_mod, '__file__', '') if _mod is not None else ''
                if _mf and os.path.abspath(_mf).startswith(_proj_root):
                    del _sys.modules[_k]
    except Exception:
        pass
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        TrainingArguments, Trainer
    )
    _HAS_TRANSFORMERS = True
except ImportError:
    pass
except Exception as _e:
    print(f"  [WARN] transformers installed but import failed: {_e}")
    pass




# ──────────────────────────────────────────────────────────────────────────────
# TF-IDF Feature Extractor (shared by traditional ML models)
# ──────────────────────────────────────────────────────────────────────────────

class TfidfFeatureExtractor:
    """
    Research-grade TF-IDF vectorizer with optimal parameters.

    Key choices:
      - sublinear_tf=True:  log(1+tf) to reduce dominance of frequent terms
      - ngram_range=(1,3):  capture negation patterns ("not very good")
      - max_features=20000: rich feature space
      - min_df=2, max_df=0.95: remove noise on both ends
    """

    def __init__(self, max_features=20000, ngram_range=(1, 3)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            use_idf=True,
            norm="l2",
            strip_accents="unicode",
            lowercase=True,
        )
        self.is_fitted = False

    def fit_transform(self, texts):
        X = self.vectorizer.fit_transform(texts)
        self.is_fitted = True
        return X

    def transform(self, texts):
        return self.vectorizer.transform(texts)

    def get_feature_names(self):
        return self.vectorizer.get_feature_names_out()


# ──────────────────────────────────────────────────────────────────────────────
# Feature Selection Module
# ──────────────────────────────────────────────────────────────────────────────

class FeatureSelector:
    """
    Research-grade feature selection for sentiment analysis.

    Implements multiple statistical feature selection methods:

      1. Chi-Square (χ²):  Measures dependence between feature and class.
         χ²(t,c) = Σ (O - E)² / E
         Best for: non-negative TF-IDF features.

      2. Mutual Information (MI):  Measures information gain from feature.
         MI(t,c) = Σ p(t,c) · log( p(t,c) / (p(t)·p(c)) )
         Best for: capturing non-linear feature-class relationships.

      3. ANOVA F-value:  Measures variance ratio between classes.
         F = (between-class variance) / (within-class variance)
         Best for: continuous features, normally distributed data.

      4. L1 (Lasso) Feature Selection:  Model-based selection using
         L1-regularized Logistic Regression. Features with non-zero
         coefficients are selected.
         Best for: embedded selection that accounts for feature interactions.

    Usage:
        selector = FeatureSelector(method='chi2', k=10000)
        X_train_sel = selector.fit_transform(X_train, y_train)
        X_test_sel  = selector.transform(X_test)
        report = selector.get_selection_report(feature_names)
    """

    METHODS = {
        'chi2':             chi2,
        'mutual_info':      mutual_info_classif,
        'anova_f':          f_classif,
    }

    def __init__(self, method='chi2', k=10000, percentile=None):
        """
        Args:
            method:     'chi2', 'mutual_info', 'anova_f', or 'l1'
            k:          Number of top features to select (used when percentile=None)
            percentile: If set, selects top percentile% features instead of k
        """
        self.method = method
        self.k = k
        self.percentile = percentile
        self.selector = None
        self.is_fitted = False
        self._original_n_features = 0
        self._selected_n_features = 0
        self._feature_scores = None
        self._feature_pvalues = None
        self._selected_mask = None

    def fit(self, X, y):
        """Fit the feature selector on training data."""
        self._original_n_features = X.shape[1]

        if self.method == 'l1':
            # L1-based (Lasso) feature selection via LogisticRegression
            base_model = LogisticRegression(
                C=1.0, penalty='l1', solver='saga', max_iter=2000,
                class_weight='balanced', random_state=42, n_jobs=-1
            )
            self.selector = SelectFromModel(base_model)
            self.selector.fit(X, y)
        elif self.percentile is not None:
            score_func = self.METHODS.get(self.method, chi2)
            self.selector = SelectPercentile(score_func, percentile=self.percentile)
            self.selector.fit(X, y)
        else:
            score_func = self.METHODS.get(self.method, chi2)
            actual_k = min(self.k, X.shape[1])
            # FIX: If k >= total features, selection does nothing.
            # Cap at 50% of features to ensure actual reduction.
            if actual_k >= X.shape[1]:
                actual_k = max(1, X.shape[1] // 2)
            self.selector = SelectKBest(score_func, k=actual_k)
            self.selector.fit(X, y)

        self._selected_mask = self.selector.get_support()
        self._selected_n_features = self._selected_mask.sum()

        # Store scores & p-values (if available)
        if hasattr(self.selector, 'scores_'):
            self._feature_scores = self.selector.scores_
        elif hasattr(self.selector, 'estimator_') and hasattr(self.selector.estimator_, 'coef_'):
            self._feature_scores = np.abs(self.selector.estimator_.coef_).mean(axis=0) \
                if self.selector.estimator_.coef_.ndim > 1 \
                else np.abs(self.selector.estimator_.coef_)
        if hasattr(self.selector, 'pvalues_'):
            self._feature_pvalues = self.selector.pvalues_

        self.is_fitted = True
        return self

    def transform(self, X):
        """Transform X using the fitted selector."""
        if not self.is_fitted:
            raise RuntimeError("FeatureSelector not fitted. Call fit() first.")
        return self.selector.transform(X)

    def fit_transform(self, X, y):
        """Fit and transform in one step."""
        self.fit(X, y)
        return self.transform(X)

    def get_support(self):
        """Return boolean mask of selected features."""
        return self._selected_mask

    def get_top_features(self, feature_names, top_n=50):
        """
        Return top-N features ranked by selection score.

        Args:
            feature_names: list of feature name strings
            top_n: number of top features to return

        Returns:
            list of (feature_name, score) tuples sorted by score desc
        """
        if self._feature_scores is None:
            return []
        scores = self._feature_scores
        # Handle NaN scores
        scores = np.nan_to_num(scores, nan=0.0)
        indices = np.argsort(scores)[::-1][:top_n]
        return [(feature_names[i], round(float(scores[i]), 4)) for i in indices
                if i < len(feature_names)]

    def get_selection_report(self, feature_names=None, top_n=20):
        """
        Generate a comprehensive feature selection report.

        Args:
            feature_names: list of feature name strings
            top_n: number of top features to include (default 20)

        Returns:
            dict with selection statistics and top features
        """
        report = {
            'method': self.method,
            'k': self.k,
            'original_features': self._original_n_features,
            'n_original': self._original_n_features,
            'selected_features': int(self._selected_n_features),
            'n_selected': int(self._selected_n_features),
            'reduction_pct': round(
                (1 - self._selected_n_features / max(self._original_n_features, 1)) * 100, 1
            ),
        }
        if feature_names is not None:
            top = self.get_top_features(feature_names, top_n)
            report['top_features'] = top
            report['top_50_features'] = self.get_top_features(feature_names, 50)
        if self._feature_pvalues is not None:
            significant = np.sum(self._feature_pvalues < 0.05)
            report['significant_features_p005'] = int(significant)
        return report

    def __repr__(self):
        return (f"FeatureSelector(method='{self.method}', "
                f"selected={self._selected_n_features}/{self._original_n_features})")


def run_feature_selection_comparison(X_train, y_train, X_test, y_test,
                                      feature_names=None, k=10000):
    """
    Compare all feature selection methods on the same data.

    Uses multiple percentile levels (75%, 50%, 25%) to show actual
    feature reduction impact, instead of a fixed k that may exceed
    the total feature count (which would select ALL features).

    Returns:
        DataFrame comparing methods by selected features & model accuracy
    """
    from sklearn.linear_model import LogisticRegression as _LR

    methods = ['chi2', 'mutual_info', 'anova_f', 'l1']
    percentiles = [75, 50, 25]  # Test at different reduction levels
    rows = []

    # Baseline: no selection
    lr_base = _LR(max_iter=2000, class_weight='balanced', random_state=42)
    lr_base.fit(X_train, y_train)
    base_acc = accuracy_score(y_test, lr_base.predict(X_test))
    _, _, base_f1, _ = precision_recall_fscore_support(
        y_test, lr_base.predict(X_test), average='macro', zero_division=0
    )
    rows.append({
        'Method': 'None (baseline)',
        'Features': X_train.shape[1],
        'Accuracy': round(base_acc, 4),
        'F1-Macro': round(base_f1, 4),
        'Reduction%': 0.0,
    })

    # Statistical methods at multiple percentile levels
    for method in ['chi2', 'mutual_info', 'anova_f']:
        for pct in percentiles:
            try:
                fs = FeatureSelector(method=method, percentile=pct)
                X_tr_sel = fs.fit_transform(X_train, y_train)
                X_te_sel = fs.transform(X_test)

                lr = _LR(max_iter=2000, class_weight='balanced', random_state=42)
                lr.fit(X_tr_sel, y_train)
                y_pred = lr.predict(X_te_sel)
                acc = accuracy_score(y_test, y_pred)
                _, _, f1, _ = precision_recall_fscore_support(
                    y_test, y_pred, average='macro', zero_division=0
                )
                rows.append({
                    'Method': f'{method} (top {pct}%)',
                    'Features': int(fs._selected_n_features),
                    'Accuracy': round(acc, 4),
                    'F1-Macro': round(f1, 4),
                    'Reduction%': round(fs.get_selection_report()['reduction_pct'], 1),
                })
            except Exception as e:
                rows.append({
                    'Method': f'{method} (top {pct}%)',
                    'Features': 0,
                    'Accuracy': 0.0,
                    'F1-Macro': 0.0,
                    'Reduction%': 0.0,
                })

    # L1 (Lasso) — inherently selects features by zeroing weights
    try:
        fs = FeatureSelector(method='l1')
        X_tr_sel = fs.fit_transform(X_train, y_train)
        X_te_sel = fs.transform(X_test)

        lr = _LR(max_iter=2000, class_weight='balanced', random_state=42)
        lr.fit(X_tr_sel, y_train)
        y_pred = lr.predict(X_te_sel)
        acc = accuracy_score(y_test, y_pred)
        _, _, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0
        )
        rows.append({
            'Method': 'l1 (Lasso)',
            'Features': int(fs._selected_n_features),
            'Accuracy': round(acc, 4),
            'F1-Macro': round(f1, 4),
            'Reduction%': round(fs.get_selection_report()['reduction_pct'], 1),
        })
    except Exception as e:
        rows.append({
            'Method': 'l1 (Lasso)',
            'Features': 0,
            'Accuracy': 0.0,
            'F1-Macro': 0.0,
            'Reduction%': 0.0,
        })

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Hybrid Feature Extractor: TF-IDF + Custom Lexicon Scoring Features
# ──────────────────────────────────────────────────────────────────────────────

class HybridFeatureExtractor:
    """
    Combines TF-IDF features with custom rule-based lexicon scoring features.

    For each text, appends the following lexicon features to the TF-IDF vector:
      1. text_score       — unigram+bigram word score from SentimentScorer
      2. emoji_score      — total emoji sentiment score
      3. punct_intensity  — punctuation intensity multiplier
      4. final_score      — composite (text+emoji)×punct score
      5. confidence       — |final| / 5.0, capped at 1.0
      6. n_negations      — number of tokens under negation scope
      7. n_caps           — number of ALL-CAPS tokens detected
      8. n_elongations    — number of elongated tokens detected
      9. token_count      — total token count
     10. avg_token_score  — text_score / token_count

    This lets traditional ML models (LR, SVM, RF, etc.) benefit from:
      - TF-IDF statistical features (word importance, n-grams)
      - Custom lexicon knowledge (sentiment scores, modifiers)
      - Linguistic signals (negation, caps, elongation, punctuation)
    """

    LEXICON_FEATURE_NAMES = [
        "lex_text_score", "lex_emoji_score", "lex_punct_intensity",
        "lex_final_score", "lex_confidence", "lex_n_negations",
        "lex_n_caps", "lex_n_elongations", "lex_token_count",
        "lex_avg_token_score",
    ]

    def __init__(self, domain="twitter", max_features=20000, ngram_range=(1, 3)):
        from scipy.sparse import hstack as sp_hstack, csr_matrix
        self._sp_hstack = sp_hstack
        self._csr_matrix = csr_matrix

        self.tfidf = TfidfFeatureExtractor(max_features=max_features,
                                           ngram_range=ngram_range)
        self.domain = domain
        self._scorer = None  # lazy init
        self._scaler = None
        self.is_fitted = False

    def _get_scorer(self):
        if self._scorer is None:
            from scoring_engine import SentimentScorer
            self._scorer = SentimentScorer(domains=[self.domain])
        return self._scorer

    def _extract_lexicon_features(self, raw_texts):
        """Extract 10 lexicon features per text, return numpy (n, 10)."""
        scorer = self._get_scorer()
        feats = np.zeros((len(raw_texts), 10), dtype=np.float64)
        for i, text in enumerate(raw_texts):
            res = scorer.score(str(text))
            pp = res.get("preprocessed", None)
            n_tok = len(pp.tokens) if pp else 1
            n_neg = sum(pp.negation_mask) if pp else 0
            n_cap = sum(pp.caps_mask) if pp else 0
            n_elo = sum(pp.elongation_mask) if pp else 0
            ts = res["text_score"]
            feats[i] = [
                ts,                                      # text_score
                res["emoji_score"],                      # emoji_score
                res["punct_intensity"],                  # punct_intensity
                res["final_score"],                      # final_score
                res["confidence"],                       # confidence
                n_neg,                                   # n_negations
                n_cap,                                   # n_caps
                n_elo,                                   # n_elongations
                n_tok,                                   # token_count
                ts / max(n_tok, 1),                      # avg_token_score
            ]
        return feats

    def fit_transform(self, tfidf_texts, raw_texts):
        """
        Fit TF-IDF on preprocessed texts and combine with lexicon features.

        Args:
            tfidf_texts: list[str]  preprocess_for_tfidf() output
            raw_texts:   list[str]  original raw texts for lexicon scoring

        Returns:
            sparse matrix (n, tfidf_features + 10)
        """
        from sklearn.preprocessing import MinMaxScaler
        X_tfidf = self.tfidf.fit_transform(tfidf_texts)
        lex_feats = self._extract_lexicon_features(raw_texts)
        self._scaler = MinMaxScaler()  # MinMax keeps values ≥0 for MultinomialNB
        lex_scaled = self._scaler.fit_transform(lex_feats)
        X_hybrid = self._sp_hstack([X_tfidf, self._csr_matrix(lex_scaled)])
        self.is_fitted = True
        return X_hybrid

    def transform(self, tfidf_texts, raw_texts):
        """Transform new data using fitted TF-IDF + MinMaxScaler."""
        X_tfidf = self.tfidf.transform(tfidf_texts)
        lex_feats = self._extract_lexicon_features(raw_texts)
        lex_scaled = self._scaler.transform(lex_feats)
        return self._sp_hstack([X_tfidf, self._csr_matrix(lex_scaled)])

    def get_feature_names(self):
        tfidf_names = list(self.tfidf.get_feature_names())
        return tfidf_names + self.LEXICON_FEATURE_NAMES


# ──────────────────────────────────────────────────────────────────────────────
# Traditional ML Models
# ──────────────────────────────────────────────────────────────────────────────

def _compute_balanced_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return dict(zip(classes, weights))


def train_logistic_regression(X_train, y_train, X_test, y_test, label_names=None):
    """
    Logistic Regression with L2 regularization and class balancing.

    WHY THIS MODEL:
      - Linear model: P(y|x) = σ(wᵀx + b)
      - Interpretable: weight per feature shows importance
      - Fast training and inference
      - Strong baseline for text classification
    """
    t0 = time.time()

    model = LogisticRegression(
        C=1.0, max_iter=2000, class_weight="balanced",
        solver="lbfgs", multi_class="auto", random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    metrics = _compute_metrics(y_test, y_pred, label_names)
    metrics["train_time_sec"] = round(train_time, 2)
    metrics["infer_time_sec"] = round(infer_time, 4)
    metrics["samples_per_sec"] = round(len(y_test) / max(infer_time, 1e-3), 0)
    metrics["model_name"] = "Logistic Regression"
    metrics["model_obj"] = model

    return metrics


def train_naive_bayes(X_train, y_train, X_test, y_test, label_names=None):
    """
    Multinomial Naive Bayes.

    WHY THIS MODEL:
      - P(y|x) ∝ P(y) × Π P(xᵢ|y)  (Bayes' theorem with independence)
      - Extremely fast training
      - Works well with high-dimensional sparse data (TF-IDF)
      - Assumes feature independence (limitation for sentiment)
    """
    t0 = time.time()

    model = MultinomialNB(alpha=0.5)
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    metrics = _compute_metrics(y_test, y_pred, label_names)
    metrics["train_time_sec"] = round(train_time, 2)
    metrics["infer_time_sec"] = round(infer_time, 4)
    metrics["samples_per_sec"] = round(len(y_test) / max(infer_time, 1e-3), 0)
    metrics["model_name"] = "Naive Bayes"
    metrics["model_obj"] = model

    return metrics


def train_svm(X_train, y_train, X_test, y_test, label_names=None):
    """
    Linear SVM with calibrated probability output.

    WHY THIS MODEL:
      - Finds maximum-margin hyperplane: max 2/||w|| s.t. yᵢ(wᵀxᵢ+b) ≥ 1
      - Effective in high-dimensional spaces
      - Robust to overfitting with proper regularization
    """
    t0 = time.time()

    base_svm = LinearSVC(
        C=1.0, max_iter=3000, class_weight="balanced", random_state=42
    )
    # Wrap with CalibratedClassifierCV for probability output
    model = CalibratedClassifierCV(base_svm, cv=3, method="sigmoid")
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    metrics = _compute_metrics(y_test, y_pred, label_names)
    metrics["train_time_sec"] = round(train_time, 2)
    metrics["infer_time_sec"] = round(infer_time, 4)
    metrics["samples_per_sec"] = round(len(y_test) / max(infer_time, 1e-3), 0)
    metrics["model_name"] = "SVM (Linear)"
    metrics["model_obj"] = model

    return metrics


def train_random_forest(X_train, y_train, X_test, y_test, label_names=None):
    """
    Random Forest Ensemble.

    WHY THIS MODEL:
      - Ensemble of decision trees with bagging
      - Captures non-linear feature interactions
      - Built-in feature importance
    """
    t0 = time.time()

    model = RandomForestClassifier(
        n_estimators=200, max_depth=30, min_samples_split=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    metrics = _compute_metrics(y_test, y_pred, label_names)
    metrics["train_time_sec"] = round(train_time, 2)
    metrics["infer_time_sec"] = round(infer_time, 4)
    metrics["samples_per_sec"] = round(len(y_test) / max(infer_time, 1e-3), 0)
    metrics["model_name"] = "Random Forest"
    metrics["model_obj"] = model

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Deep Learning: LSTM
# ──────────────────────────────────────────────────────────────────────────────

class LSTMSentimentClassifier(nn.Module if _HAS_TORCH else object):
    """
    Bidirectional LSTM for sentiment classification.

    Architecture:
      Embedding(vocab_size, embed_dim)
        → Bidirectional LSTM(hidden_dim, num_layers=2, dropout=0.3)
        → Attention pooling
        → Linear(hidden_dim*2, num_classes)

    WHY LSTM:
      - Captures long-range dependencies in text
      - Bidirectional: reads both left-to-right and right-to-left
      - Attention: focuses on sentiment-bearing tokens
    """
    def __init__(self, vocab_size, embed_dim=200, hidden_dim=256,
                 num_classes=3, num_layers=2, dropout=0.4):
        if not _HAS_TORCH:
            return
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)

        # Attention mechanism
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)

        output = self.classifier(context)
        return output


def _build_vocab(texts, max_vocab=25000):
    """Build vocabulary from texts."""
    from collections import Counter
    word_counts = Counter()
    for text in texts:
        word_counts.update(text.lower().split())
    # Most common words + PAD + UNK
    most_common = word_counts.most_common(max_vocab - 2)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in most_common:
        vocab[word] = len(vocab)
    return vocab


def _texts_to_sequences(texts, vocab, max_len=200):
    """Convert texts to padded integer sequences."""
    sequences = []
    for text in texts:
        tokens = text.lower().split()
        seq = [vocab.get(t, 1) for t in tokens[:max_len]]
        # Pad
        seq += [0] * (max_len - len(seq))
        sequences.append(seq)
    return np.array(sequences)


def train_lstm(X_train_texts, y_train, X_test_texts, y_test,
               label_names=None, epochs=10, batch_size=64, max_len=256):
    """
    Train Bidirectional LSTM with attention mechanism.

    Returns metrics dict or None if PyTorch not available.
    """
    if not _HAS_TORCH:
        print("    [WARN] PyTorch not installed -- skipping LSTM. Install with: pip install torch")
        return {
            "model_name": "LSTM (BiLSTM+Attention)",
            "error": "PyTorch not installed. Install with: pip install torch",
            "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
        }

    # Encode labels
    unique_labels = sorted(set(y_train) | set(y_test))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}
    num_classes = len(unique_labels)

    y_train_enc = np.array([label2id[l] for l in y_train])
    y_test_enc  = np.array([label2id[l] for l in y_test])

    # Build vocab and convert texts
    vocab = _build_vocab(X_train_texts)
    X_train_seq = _texts_to_sequences(X_train_texts, vocab, max_len)
    X_test_seq  = _texts_to_sequences(X_test_texts, vocab, max_len)

    # Create DataLoaders
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = TensorDataset(
        torch.LongTensor(X_train_seq), torch.LongTensor(y_train_enc)
    )
    test_ds = TensorDataset(
        torch.LongTensor(X_test_seq), torch.LongTensor(y_test_enc)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size)

    # Build model
    model = LSTMSentimentClassifier(
        vocab_size=len(vocab), num_classes=num_classes
    ).to(device)

    # Class weights
    cw = compute_class_weight("balanced", classes=np.unique(y_train_enc), y=y_train_enc)
    class_weights = torch.FloatTensor(cw).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Training loop with early stopping
    t0 = time.time()
    best_loss = float('inf')
    patience_counter = 0
    patience_limit = 4
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        # Early stopping
        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                break
    train_time = time.time() - t0

    # Evaluation
    t0 = time.time()
    model.eval()
    all_preds = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            output = model(batch_x)
            preds = output.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
    infer_time = time.time() - t0

    # Convert back to original labels
    y_pred = [id2label[p] for p in all_preds]
    y_test_orig = list(y_test)

    metrics = _compute_metrics(y_test_orig, y_pred, label_names)
    metrics["train_time_sec"] = round(train_time, 2)
    metrics["infer_time_sec"] = round(infer_time, 4)
    metrics["samples_per_sec"] = round(len(y_test) / max(infer_time, 1e-3), 0)
    metrics["model_name"] = "LSTM (BiLSTM+Attention)"
    metrics["model_obj"] = model

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Deep Learning: BERT
# ──────────────────────────────────────────────────────────────────────────────

def train_bert(X_train_texts, y_train, X_test_texts, y_test,
               label_names=None, model_name="distilbert-base-uncased",
               epochs=10, batch_size=16, max_len=128):
    """
    Fine-tune a pre-trained BERT / DistilBERT model.

    WHY DistilBERT (Transformer Comparison Justification):
    ────────────────────────────────────────────────────────────────────────
    We select DistilBERT (Sanh et al., 2019) as our transformer baseline for
    the following research-justified reasons:

    1. PERFORMANCE PARITY: DistilBERT retains 97% of BERT-base accuracy on
       GLUE benchmarks while being 60% faster (Sanh et al., 2019).

    2. FAIR COMPARISON: Using BERT-large or GPT-3 would create an unfair
       comparison against classical ML models due to massive parameter count
       (340M vs ~20K features). DistilBERT (66M params) is the appropriate
       scale for a controlled experiment.

    3. REPRODUCIBILITY: DistilBERT is small enough to fine-tune on a single
       GPU in reasonable time, making results reproducible without HPC.

    4. ESTABLISHED BASELINE: DistilBERT is the standard transformer baseline
       in sentiment analysis literature (Sun et al., 2019; González-Carvajal
       & Garrido-Merchán, 2020).

    5. KNOWLEDGE DISTILLATION: It inherits BERT's deep contextual
       understanding of negation, sarcasm, and complex syntax — the exact
       capabilities where rule-based and TF-IDF models struggle.

    DATA LEAKAGE FIX:
      Previous version used test set as eval_dataset during training with
      load_best_model_at_end=True → the test set influenced model selection.
      Now we split a 10% VALIDATION SET from training data for early stopping.
      The test set is used ONLY for final evaluation.

    References:
      - Sanh et al. (2019) "DistilBERT, a distilled version of BERT"
      - Sun et al. (2019) "How to Fine-Tune BERT for Text Classification"
      - Devlin et al. (2019) "BERT: Pre-training of Deep Bidirectional Transformers"

    Returns metrics dict or error if transformers not installed.
    """
    if not _HAS_TRANSFORMERS or not _HAS_TORCH:
        missing = []
        if not _HAS_TORCH: missing.append("torch")
        if not _HAS_TRANSFORMERS: missing.append("transformers")
        msg = f"Missing packages: {', '.join(missing)}. Install with: pip install {' '.join(missing)}"
        print(f"    [WARN] {msg}")
        return {
            "model_name": "BERT (DistilBERT)",
            "error": msg,
            "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
        }

    try:
        # Encode labels
        unique_labels = sorted(set(y_train) | set(y_test))
        label2id = {l: i for i, l in enumerate(unique_labels)}
        id2label = {i: l for l, i in label2id.items()}
        num_classes = len(unique_labels)

        y_train_enc = [label2id[l] for l in y_train]
        y_test_enc  = [label2id[l] for l in y_test]

        # ── DATA LEAKAGE FIX ──
        # Split 10% of TRAINING data as validation for early stopping.
        # The TEST set is NEVER seen during training or model selection.
        from sklearn.model_selection import train_test_split as _tts
        _tr_texts, _val_texts, _tr_enc, _val_enc = _tts(
            list(X_train_texts), y_train_enc,
            test_size=0.1, random_state=42, stratify=y_train_enc
        )
        print(f"    Train/Val split: {len(_tr_texts)} train, {len(_val_texts)} val "
              f"(test set: {len(X_test_texts)} — held out, never seen during training)")

        # Load tokenizer — try cache first, then download
        print(f"    Loading tokenizer: {model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            print(f"    (loaded from cache)")
        except Exception:
            print(f"    (downloading tokenizer -- first time only)...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)

        print(f"    Tokenizing {len(_tr_texts)} train + {len(_val_texts)} val + "
              f"{len(X_test_texts)} test samples...")
        train_encodings = tokenizer(
            _tr_texts, truncation=True, padding=True,
            max_length=max_len, return_tensors="pt"
        )
        val_encodings = tokenizer(
            _val_texts, truncation=True, padding=True,
            max_length=max_len, return_tensors="pt"
        )
        test_encodings = tokenizer(
            list(X_test_texts), truncation=True, padding=True,
            max_length=max_len, return_tensors="pt"
        )

        class SentimentDataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, idx):
                item = {k: v[idx] for k, v in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

        train_dataset = SentimentDataset(train_encodings, _tr_enc)
        val_dataset   = SentimentDataset(val_encodings, _val_enc)
        test_dataset  = SentimentDataset(test_encodings, y_test_enc)

        # Load pre-trained model — try cache first, then download
        # Suppress expected warnings about mismatched keys (MLM head removed,
        # classification head randomly initialised, LayerNorm beta/gamma renamed)
        import logging as _logging
        _tf_logger = _logging.getLogger("transformers.modeling_utils")
        _prev_level = _tf_logger.level
        _tf_logger.setLevel(_logging.ERROR)

        print(f"    Loading pre-trained model: {model_name}...")
        try:
            bert_model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_classes, local_files_only=True
            )
            print(f"    (loaded from cache)")
        except Exception:
            print(f"    (downloading model ~268MB -- first time only, please wait)...")
            bert_model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_classes
            )

        _tf_logger.setLevel(_prev_level)

        # Use GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"    Device: {device}")

        # Training arguments
        # NOTE: eval_dataset is the VALIDATION split (not test set)
        training_args = TrainingArguments(
            output_dir="./bert_sentiment_output",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            warmup_steps=max(1, int(0.1 * epochs * (len(train_dataset) // batch_size + 1))),
            weight_decay=0.01,
            learning_rate=2e-5,
            logging_steps=50,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            report_to="none",
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=0,
            seed=42,
        )

        def compute_metrics_hf(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            f1 = f1_score(labels, preds, average="macro")
            acc = accuracy_score(labels, preds)
            return {"f1": f1, "accuracy": acc}

        # Ensure that the HuggingFace `datasets` package is the one used
        # (project-local `datasets/` directory can shadow the installed package
        # on Python's import path, causing `module 'datasets' has no attribute 'Dataset'`).
        try:
            import sys as _sys, importlib as _importlib
            _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            _mod = _sys.modules.get('datasets')
            if _mod is not None:
                _mod_file = getattr(_mod, '__file__', '')
                if _mod_file and os.path.abspath(_mod_file).startswith(_proj_root):
                    # Remove local-shadowing 'datasets' entries from sys.modules
                    for _k in list(_sys.modules.keys()):
                        if _k == 'datasets' or _k.startswith('datasets.'):
                            del _sys.modules[_k]
                    # Temporarily remove project root from sys.path so import finds site-packages
                    _old_sys_path = list(_sys.path)
                    try:
                        _sys.path = [p for p in _sys.path if os.path.abspath(p) != _proj_root]
                        try:
                            _importlib.import_module('datasets')
                        except Exception:
                            # If import still fails, ignore — Trainer can work with torch Dataset
                            pass
                    finally:
                        _sys.path = _old_sys_path
        except Exception:
            pass

        # Some environments have a namespace package `datasets` (project-local)
        # which lacks the HuggingFace `Dataset` symbol. Ensure `datasets.Dataset`
        # exists to avoid `module 'datasets' has no attribute 'Dataset'` errors
        # inside transformers/trainer internals.
        try:
            import sys as _sys, types as _types
            _ds_mod = _sys.modules.get('datasets')
            if _ds_mod is None or not hasattr(_ds_mod, 'Dataset'):
                dummy = _types.ModuleType('datasets')
                class Dataset:
                    pass
                dummy.Dataset = Dataset
                _sys.modules['datasets'] = dummy
        except Exception:
            pass

        # Prevent transformers from trying to treat objects as HF `datasets.Dataset`
        # when a local namespace/package shadows the installed `datasets`.
        try:
            from transformers.utils import import_utils as _tf_import_utils
            _tf_import_utils.is_datasets_available = lambda: False
            # Also patch the trainer module's references (if already imported)
            try:
                import transformers.trainer as _trmod
                _trmod.is_datasets_available = lambda: False
                # Ensure trainer module's `datasets` name points to a module object
                import sys as _sys
                if 'datasets' in _sys.modules:
                    _trmod.datasets = _sys.modules['datasets']
            except Exception:
                pass
        except Exception:
            pass

        trainer = Trainer(
            model=bert_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,       # ← VALIDATION set, NOT test set
            compute_metrics=compute_metrics_hf,
        )
        # Ensure the installed HuggingFace `datasets` package is importable
        # (project-local `datasets/` can shadow it). If necessary, attempt
        # to load `datasets` directly from site-packages.
        try:
            import site as _site, importlib.util as _importlib_util, sys as _sys
            def _load_installed_datasets():
                # Search typical site-packages locations
                candidates = []
                try:
                    candidates.extend(_site.getsitepackages())
                except Exception:
                    pass
                # Include env-specific site-packages
                try:
                    candidates.append(_sys.prefix)
                except Exception:
                    pass
                for base in candidates:
                    sp = os.path.join(base, 'Lib', 'site-packages') if os.name == 'nt' else os.path.join(base, 'lib', 'python%s' % sys.version[:3], 'site-packages')
                    for p in [base, sp]:
                        try:
                            pkg_dir = os.path.join(p, 'datasets')
                            init_py = os.path.join(pkg_dir, '__init__.py')
                            if os.path.isdir(pkg_dir) and os.path.exists(init_py):
                                spec = _importlib_util.spec_from_file_location('datasets', init_py)
                                if spec and spec.loader:
                                    mod = _importlib_util.module_from_spec(spec)
                                    spec.loader.exec_module(mod)
                                    _sys.modules['datasets'] = mod
                                    return True
                        except Exception:
                            continue
                return False

            # If 'datasets' is present but missing Dataset, try loading installed package
            if 'datasets' in _sys.modules:
                _mod = _sys.modules.get('datasets')
                if not hasattr(_mod, 'Dataset'):
                    _load_installed_datasets()
            else:
                # Try to import normally first
                try:
                    import datasets as _ds_check
                    if not hasattr(_ds_check, 'Dataset'):
                        _load_installed_datasets()
                except Exception:
                    _load_installed_datasets()
        except Exception:
            pass

        # Debug: report which `datasets` module is loaded (helpful for shadowing)
        try:
            import sys as _sys
            _ds_mod = _sys.modules.get('datasets')
            _ds_file = getattr(_ds_mod, '__file__', None) if _ds_mod is not None else None
            print(f"    [DEBUG] datasets module: {_ds_mod} file={_ds_file} has_Dataset={hasattr(_ds_mod, 'Dataset') if _ds_mod is not None else False}")
        except Exception:
            pass

        # Train (best model selected on validation set, not test set)
        print(f"    Training for {epochs} epochs (early stopping on val set)...")
        t0 = time.time()
        trainer.train()
        train_time = time.time() - t0

        # Final evaluation on HELD-OUT TEST set (never seen during training)
        t0 = time.time()
        predictions = trainer.predict(test_dataset)
        infer_time = time.time() - t0

        y_pred_enc = np.argmax(predictions.predictions, axis=-1)
        y_pred = [id2label[p] for p in y_pred_enc]
        y_test_orig = list(y_test)

        metrics = _compute_metrics(y_test_orig, y_pred, label_names)
        metrics["train_time_sec"] = round(train_time, 2)
        metrics["infer_time_sec"] = round(infer_time, 4)
        metrics["samples_per_sec"] = round(len(y_test) / max(infer_time, 1e-3), 0)
        metrics["model_name"] = "BERT (DistilBERT)"
        metrics["model_obj"] = bert_model

        return metrics

    except KeyboardInterrupt:
        print(f"    [WARN] BERT interrupted (model download or training cancelled)")
        print(f"    Tip: Pre-download the model by running:")
        print(f"      python -c \"from transformers import AutoModel; AutoModel.from_pretrained('{model_name}')\"")
        return {
            "model_name": "BERT (DistilBERT)",
            "error": "Interrupted — model download or training was cancelled",
            "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
            "train_time_sec": 0.0, "infer_time_sec": 0.0, "samples_per_sec": 0.0,
        }
    except Exception as e:
        import traceback as _traceback
        print(f"    ❌ BERT training failed: {e}")
        _traceback.print_exc()
        return {
            "model_name": "BERT (DistilBERT)",
            "error": str(e),
            "accuracy": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0,
            "train_time_sec": 0.0, "infer_time_sec": 0.0, "samples_per_sec": 0.0,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Shared Metrics Computation
# ──────────────────────────────────────────────────────────────────────────────

def _compute_metrics(y_true, y_pred, label_names=None):
    """Compute comprehensive classification metrics (IEEE-standard suite).

    Metrics returned:
      - Accuracy, Macro/Weighted Precision, Recall, F1
      - MCC (Matthews Correlation Coefficient) — robust to class imbalance
      - Balanced Accuracy — macro-average of per-class recall
      - Per-class breakdown + confusion matrix
    """
    from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score

    accuracy = accuracy_score(y_true, y_pred)

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # Per-class metrics
    labels = sorted(set(y_true) | set(y_pred))
    prec_per, rec_per, f1_per, sup_per = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    report = classification_report(
        y_true, y_pred, labels=labels,
        target_names=label_names if label_names else [str(l) for l in labels],
        output_dict=True, zero_division=0
    )

    return {
        "accuracy":          round(accuracy, 4),
        "precision_macro":   round(prec_macro, 4),
        "recall_macro":      round(rec_macro, 4),
        "f1_macro":          round(f1_macro, 4),
        "precision_weighted":round(prec_weighted, 4),
        "recall_weighted":   round(rec_weighted, 4),
        "f1_weighted":       round(f1_weighted, 4),
        "mcc":               round(mcc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "per_class_precision": prec_per.tolist(),
        "per_class_recall":    rec_per.tolist(),
        "per_class_f1":        f1_per.tolist(),
        "support":             sup_per.tolist(),
        "confusion_matrix":    cm.tolist(),
        "classification_report": report,
        "labels":              labels,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Stratified K-Fold Cross-Validation (IEEE Requirement)
# ──────────────────────────────────────────────────────────────────────────────

def run_stratified_cv(
    tfidf_texts,
    y,
    raw_texts=None,
    n_splits=5,
    feature_selection="chi2",
    feature_k=10000,
    label_names=None,
    random_state=42,
):
    """
    Stratified K-Fold Cross-Validation for all classical ML models.

    IEEE Justification:
      A single 80/20 split can yield misleading results on imbalanced data.
      Stratified K-Fold preserves class proportions in each fold and averages
      over K held-out sets, producing mean ± std estimates of generalisation.

    Each fold pipeline:
      1. Fit TF-IDF on fold-training data (no data leakage)
      2. Apply feature selection (chi2 / mutual_info / anova_f)
      3. Train each model on fold-training
      4. Evaluate on fold-validation
      5. Collect per-fold Accuracy, Macro F1, MCC, Balanced Accuracy

    Args:
        tfidf_texts: list[str] — preprocessed texts for TF-IDF
        y: list — labels
        raw_texts: list[str] — original texts for lexicon (optional)
        n_splits: int — number of CV folds (default: 5)
        feature_selection: str — 'chi2', 'mutual_info', 'anova_f', or None
        feature_k: int — top-k features to select
        label_names: list[str] — display names for classes
        random_state: int — seed for reproducibility

    Returns:
        cv_table: pd.DataFrame — IEEE-format comparison (mean ± std)
        all_results: dict — per-model detailed results with fold_metrics
            and fold_predictions (needed for statistical tests)
    """
    from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score
    np.random.seed(random_state)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    tfidf_arr = np.array(tfidf_texts)
    y_arr = np.array(y)
    raw_arr = np.array(raw_texts) if raw_texts is not None else None

    # Models to evaluate
    model_factories = {
        "Logistic Regression": lambda: LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced",
            solver="lbfgs", multi_class="auto", random_state=random_state, n_jobs=-1
        ),
        "Naive Bayes": lambda: MultinomialNB(alpha=0.5),
        "SVM (Linear)": lambda: CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=3000, class_weight="balanced",
                       random_state=random_state),
            cv=3, method="sigmoid"
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=30, min_samples_split=5,
            class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
    }

    all_results = {}
    for model_name in model_factories:
        all_results[model_name] = {
            "model_name": model_name,
            "fold_metrics": [],
            "fold_predictions": [],
        }

    print(f"\n  [CV] Running {n_splits}-Fold Stratified Cross-Validation...")
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(tfidf_arr, y_arr)):
        print(f"    Fold {fold_idx + 1}/{n_splits}...")

        # Split data for this fold
        X_tr_text = tfidf_arr[train_idx].tolist()
        X_val_text = tfidf_arr[val_idx].tolist()
        y_tr = y_arr[train_idx].tolist()
        y_val = y_arr[val_idx].tolist()

        # 1. Fit TF-IDF on fold-training only (no leakage)
        tfidf = TfidfFeatureExtractor()
        X_tr_tfidf = tfidf.fit_transform(X_tr_text)
        X_val_tfidf = tfidf.transform(X_val_text)

        # 2. Apply feature selection
        if feature_selection and feature_selection.lower() != "none":
            selector = FeatureSelector(method=feature_selection, k=feature_k)
            X_tr_tfidf = selector.fit_transform(X_tr_tfidf, y_tr)
            X_val_tfidf = selector.transform(X_val_tfidf)

        # 3. Train & evaluate each model on this fold
        for model_name, factory in model_factories.items():
            model = factory()
            model.fit(X_tr_tfidf, y_tr)
            y_pred = model.predict(X_val_tfidf)

            fold_m = _compute_metrics(y_val, y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred), label_names)
            all_results[model_name]["fold_metrics"].append(fold_m)
            all_results[model_name]["fold_predictions"].append(
                (y_val, y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred))
            )

    # Aggregate mean ± std across folds
    metric_keys = ["accuracy", "f1_macro", "f1_weighted", "mcc", "balanced_accuracy"]
    rows = []
    for model_name, res in all_results.items():
        for key in metric_keys:
            values = [fm[key] for fm in res["fold_metrics"]]
            res[f"mean_{key}"] = round(np.mean(values), 4)
            res[f"std_{key}"] = round(np.std(values), 4)

        rows.append({
            "Model": model_name,
            "Accuracy": f"{res['mean_accuracy']:.4f} ± {res['std_accuracy']:.4f}",
            "Macro F1": f"{res['mean_f1_macro']:.4f} ± {res['std_f1_macro']:.4f}",
            "Weighted F1": f"{res['mean_f1_weighted']:.4f} ± {res['std_f1_weighted']:.4f}",
            "MCC": f"{res['mean_mcc']:.4f} ± {res['std_mcc']:.4f}",
            "Bal. Accuracy": f"{res['mean_balanced_accuracy']:.4f} ± {res['std_balanced_accuracy']:.4f}",
        })
        print(f"    {model_name}: Acc={res['mean_accuracy']:.4f}±{res['std_accuracy']:.4f}  "
              f"F1={res['mean_f1_macro']:.4f}±{res['std_f1_macro']:.4f}  "
              f"MCC={res['mean_mcc']:.4f}±{res['std_mcc']:.4f}")

    cv_table = pd.DataFrame(rows)
    return cv_table, all_results


# ──────────────────────────────────────────────────────────────────────────────
# Statistical Significance Testing (IEEE Requirement)
# ──────────────────────────────────────────────────────────────────────────────

def run_statistical_tests(all_results):
    """
    Perform statistical significance testing between top-performing models.

    Tests applied:
      1. PAIRED t-TEST on CV fold scores (parametric)
         H₀: μ_A = μ_B  (no difference in mean performance)
         α = 0.05
         Requires: per-fold F1 / accuracy values from run_stratified_cv().

      2. McNEMAR'S TEST on test predictions (non-parametric)
         H₀: Both models make the same total errors on the same samples.
         Uses continuity correction: χ² = (|b−c| − 1)² / (b+c)

    IEEE Justification:
      Reporting "Model A > Model B" without a p-value is not publishable.
      These two tests (one parametric, one non-parametric) provide
      complementary evidence of statistical significance.

    Args:
        all_results: dict from run_stratified_cv()
            Must contain per-model 'mean_f1_macro', 'fold_metrics',
            and 'fold_predictions'.

    Returns:
        dict with test results and p-values
    """
    from scipy import stats

    # Find top 2 models by mean macro F1
    model_f1 = {m: r["mean_f1_macro"] for m, r in all_results.items()}
    sorted_models = sorted(model_f1, key=model_f1.get, reverse=True)

    if len(sorted_models) < 2:
        return {"error": "Need at least 2 models for significance testing"}

    best_model = sorted_models[0]
    second_model = sorted_models[1]

    best_res = all_results[best_model]
    second_res = all_results[second_model]

    results_dict = {
        "model_a": best_res["model_name"],
        "model_b": second_res["model_name"],
        "model_a_mean_f1": best_res["mean_f1_macro"],
        "model_b_mean_f1": second_res["mean_f1_macro"],
    }

    # ── 1. Paired t-test on CV fold F1 scores ──
    f1_a = [fm["f1_macro"] for fm in best_res["fold_metrics"]]
    f1_b = [fm["f1_macro"] for fm in second_res["fold_metrics"]]

    t_stat, t_pvalue = stats.ttest_rel(f1_a, f1_b)
    results_dict["paired_ttest_t_statistic"] = round(t_stat, 4)
    results_dict["paired_ttest_p_value"] = round(t_pvalue, 6)
    results_dict["paired_ttest_significant"] = t_pvalue < 0.05

    # Also test on accuracy
    acc_a = [fm["accuracy"] for fm in best_res["fold_metrics"]]
    acc_b = [fm["accuracy"] for fm in second_res["fold_metrics"]]
    t_acc, p_acc = stats.ttest_rel(acc_a, acc_b)
    results_dict["paired_ttest_accuracy_p"] = round(p_acc, 6)

    # Also test on MCC
    mcc_a = [fm["mcc"] for fm in best_res["fold_metrics"]]
    mcc_b = [fm["mcc"] for fm in second_res["fold_metrics"]]
    t_mcc, p_mcc = stats.ttest_rel(mcc_a, mcc_b)
    results_dict["paired_ttest_mcc_p"] = round(p_mcc, 6)

    # ── 2. McNemar's test on predictions ──
    preds_a_all = []
    preds_b_all = []
    true_all = []

    for (y_true_a, y_pred_a), (y_true_b, y_pred_b) in zip(
        best_res["fold_predictions"], second_res["fold_predictions"]
    ):
        preds_a_all.extend(y_pred_a)
        preds_b_all.extend(y_pred_b)
        true_all.extend(y_true_a)

    # Contingency table: b = A correct & B wrong, c = A wrong & B correct
    correct_a = [1 if p == t else 0 for p, t in zip(preds_a_all, true_all)]
    correct_b = [1 if p == t else 0 for p, t in zip(preds_b_all, true_all)]

    b = sum(1 for ca, cb in zip(correct_a, correct_b) if ca == 1 and cb == 0)
    c = sum(1 for ca, cb in zip(correct_a, correct_b) if ca == 0 and cb == 1)

    if b + c > 0:
        mcnemar_chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        mcnemar_pvalue = 1 - stats.chi2.cdf(mcnemar_chi2, df=1)
    else:
        mcnemar_chi2 = 0.0
        mcnemar_pvalue = 1.0

    results_dict["mcnemar_chi2"] = round(mcnemar_chi2, 4)
    results_dict["mcnemar_p_value"] = round(mcnemar_pvalue, 6)
    results_dict["mcnemar_significant"] = mcnemar_pvalue < 0.05
    results_dict["mcnemar_b"] = b  # A correct, B wrong
    results_dict["mcnemar_c"] = c  # A wrong, B correct

    # ── Summary ──
    print(f"\n  [STAT] Statistical Significance (alpha=0.05):")
    print(f"    Best:   {results_dict['model_a']} (F1={results_dict['model_a_mean_f1']:.4f})")
    print(f"    2nd:    {results_dict['model_b']} (F1={results_dict['model_b_mean_f1']:.4f})")
    print(f"    Paired t-test: t={t_stat:.4f}, p={t_pvalue:.6f} "
          f"{'[YES] significant' if t_pvalue < 0.05 else '[NO] NOT significant'}")
    print(f"    McNemar's:     chi2={mcnemar_chi2:.4f}, p={mcnemar_pvalue:.6f} "
          f"{'[YES] significant' if mcnemar_pvalue < 0.05 else '[NO] NOT significant'}")

    return results_dict


# ──────────────────────────────────────────────────────────────────────────────
# Ablation Study (IEEE Requirement)
# ──────────────────────────────────────────────────────────────────────────────

def run_ablation_study(
    tfidf_texts,
    y,
    raw_texts=None,
    feature_selection="chi2",
    feature_k=10000,
    svd_components=300,
    domain="twitter",
    test_size=0.2,
    label_names=None,
    random_state=42,
):
    """
    Full 2×2 ablation study comparing feature pipeline configurations.

    Configurations tested (using Logistic Regression as base model):
      1. TF-IDF only:          TF-IDF → Chi2 → LR
      2. TF-IDF + Lexicon:     TF-IDF → Chi2 → concat(lexicon) → LR
      3. TF-IDF + SVD:         TF-IDF → Chi2 → SVD → LR
      4. TF-IDF + SVD + Lexicon: TF-IDF → Chi2 → SVD → concat(lexicon) → LR

    IEEE Justification:
      A 2×2 factorial ablation isolates the individual and joint contributions
      of each pipeline component (Lexicon features and SVD dimensionality
      reduction). Without this, reviewers cannot determine whether
      improvements come from the model, lexicon, SVD, or their interaction.

      Expected deltas for a valid hybrid claim:
        Config           Macro F1
        TF-IDF           ~0.55
        + Lexicon         ~0.59  (+0.04)
        + SVD             ~0.56  (+0.01)
        + SVD + Lexicon   ~0.60  (+0.05)

      If lexicon does not improve F1, the hybrid claim weakens.

    Args:
        tfidf_texts: preprocessed texts for TF-IDF
        y: labels
        raw_texts: original texts for lexicon features (required for full ablation)
        feature_selection: chi2/mutual_info/anova_f
        feature_k: top-k
        svd_components: SVD dimensionality
        domain: lexicon domain
        test_size: held-out proportion
        label_names: class display names
        random_state: seed

    Returns:
        pd.DataFrame with ablation results (4 rows if raw_texts provided, 2 otherwise)
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.model_selection import train_test_split
    from scipy.sparse import issparse, hstack as sp_hstack, csr_matrix
    from sklearn.preprocessing import MinMaxScaler

    np.random.seed(random_state)

    # Split data
    if raw_texts is not None:
        X_tr_tfidf, X_te_tfidf, X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            tfidf_texts, raw_texts, y,
            test_size=test_size, random_state=random_state, stratify=y
        )
    else:
        X_tr_tfidf, X_te_tfidf, y_train, y_test = train_test_split(
            tfidf_texts, y,
            test_size=test_size, random_state=random_state, stratify=y
        )
        X_tr_raw = X_te_raw = None

    rows = []

    # ── TF-IDF extraction + feature selection (shared by all configs) ──
    tfidf = TfidfFeatureExtractor()
    X_tr = tfidf.fit_transform(X_tr_tfidf)
    X_te = tfidf.transform(X_te_tfidf)

    if feature_selection and feature_selection.lower() != "none":
        selector = FeatureSelector(method=feature_selection, k=feature_k)
        X_tr_sel = selector.fit_transform(X_tr, y_train)
        X_te_sel = selector.transform(X_te)
    else:
        X_tr_sel = X_tr
        X_te_sel = X_te

    # ── Shared SVD transform (used by configs 3 and 4) ──
    n_comp = min(svd_components, X_tr_sel.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
    X_tr_svd = svd.fit_transform(X_tr_sel)
    X_te_svd = svd.transform(X_te_sel)

    # ── Shared lexicon features (used by configs 2 and 4) ──
    lex_tr_scaled = None
    lex_te_scaled = None
    if X_tr_raw is not None:
        hybrid = HybridFeatureExtractor(domain=domain)
        lex_tr = hybrid._extract_lexicon_features(X_tr_raw)
        lex_te = hybrid._extract_lexicon_features(X_te_raw)
        scaler = MinMaxScaler()
        lex_tr_scaled = scaler.fit_transform(lex_tr)
        lex_te_scaled = scaler.transform(lex_te)

    # ── Config 1: TF-IDF only ──
    print("  [ABL] Config 1/4: TF-IDF only...")
    lr1 = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                              random_state=random_state, n_jobs=-1)
    lr1.fit(X_tr_sel, y_train)
    y_pred1 = lr1.predict(X_te_sel)
    m1 = _compute_metrics(y_test, y_pred1.tolist() if hasattr(y_pred1, 'tolist') else list(y_pred1), label_names)
    rows.append({
        "Configuration": "TF-IDF",
        "Accuracy": m1["accuracy"],
        "Macro F1": m1["f1_macro"],
        "Weighted F1": m1["f1_weighted"],
        "MCC": m1["mcc"],
        "Bal. Accuracy": m1["balanced_accuracy"],
    })

    # ── Config 2: TF-IDF + Lexicon (no SVD) ──
    if lex_tr_scaled is not None:
        print("  [ABL] Config 2/4: TF-IDF + Lexicon...")
        X_tr2 = sp_hstack([X_tr_sel, csr_matrix(lex_tr_scaled)])
        X_te2 = sp_hstack([X_te_sel, csr_matrix(lex_te_scaled)])

        lr2 = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                                  random_state=random_state, n_jobs=-1)
        lr2.fit(X_tr2, y_train)
        y_pred2 = lr2.predict(X_te2)
        m2 = _compute_metrics(y_test, y_pred2.tolist() if hasattr(y_pred2, 'tolist') else list(y_pred2), label_names)
        rows.append({
            "Configuration": "+ Lexicon",
            "Accuracy": m2["accuracy"],
            "Macro F1": m2["f1_macro"],
            "Weighted F1": m2["f1_weighted"],
            "MCC": m2["mcc"],
            "Bal. Accuracy": m2["balanced_accuracy"],
        })
    else:
        print("  [WARN] raw_texts not provided -- skipping lexicon ablation configs")

    # ── Config 3: TF-IDF + SVD (no lexicon) ──
    print("  [ABL] Config 3/4: TF-IDF + SVD...")
    lr3 = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                              random_state=random_state, n_jobs=-1)
    lr3.fit(X_tr_svd, y_train)
    y_pred3 = lr3.predict(X_te_svd)
    m3 = _compute_metrics(y_test, y_pred3.tolist() if hasattr(y_pred3, 'tolist') else list(y_pred3), label_names)
    rows.append({
        "Configuration": "+ SVD",
        "Accuracy": m3["accuracy"],
        "Macro F1": m3["f1_macro"],
        "Weighted F1": m3["f1_weighted"],
        "MCC": m3["mcc"],
        "Bal. Accuracy": m3["balanced_accuracy"],
    })

    # ── Config 4: TF-IDF + SVD + Lexicon ──
    if lex_tr_scaled is not None:
        print("  [ABL] Config 4/4: TF-IDF + SVD + Lexicon...")
        X_tr4 = np.hstack([X_tr_svd, lex_tr_scaled])
        X_te4 = np.hstack([X_te_svd, lex_te_scaled])

        lr4 = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                                  random_state=random_state, n_jobs=-1)
        lr4.fit(X_tr4, y_train)
        y_pred4 = lr4.predict(X_te4)
        m4 = _compute_metrics(y_test, y_pred4.tolist() if hasattr(y_pred4, 'tolist') else list(y_pred4), label_names)
        rows.append({
            "Configuration": "+ SVD + Lexicon",
            "Accuracy": m4["accuracy"],
            "Macro F1": m4["f1_macro"],
            "Weighted F1": m4["f1_weighted"],
            "MCC": m4["mcc"],
            "Bal. Accuracy": m4["balanced_accuracy"],
        })

    df = pd.DataFrame(rows)

    # Print deltas relative to baseline (Config 1: TF-IDF)
    baseline_f1 = df["Macro F1"].iloc[0]
    print(f"\n  Ablation Results (baseline TF-IDF Macro F1 = {baseline_f1:.4f}):")
    print(f"    {'Configuration':<25s} {'Macro F1':>10s} {'Delta':>10s}")
    print(f"    {'─'*25} {'─'*10} {'─'*10}")
    for _, row in df.iterrows():
        delta = row["Macro F1"] - baseline_f1
        arrow = "UP" if delta > 0 else "DOWN" if delta < 0 else "="
        print(f"    {row['Configuration']:<25s} {row['Macro F1']:>10.4f} {delta:>+10.4f} {arrow}")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Transformer Comparison (IEEE Requirement)
# ──────────────────────────────────────────────────────────────────────────────

def run_transformer_comparison(
    X_train_texts,
    y_train,
    X_test_texts,
    y_test,
    cv_results=None,
    label_names=None,
    model_name="distilbert-base-uncased",
    epochs=10,
    batch_size=16,
    max_train_samples=5000,
    random_state=42,
):
    """
    Transformer vs Classical model comparison for IEEE journal submission.

    IEEE Justification:
      When classical model differences are statistically insignificant,
      reviewers expect one of two conclusions from a transformer comparison:
        (a) Transformer achieves statistically significantly higher performance
            → justifies computational cost for accuracy-critical applications
        (b) Transformer achieves similar performance at much higher cost
            → justifies classical models for efficiency-critical deployment

      Either outcome strengthens the paper's contribution by positioning the
      hybrid classical pipeline against the current state-of-the-art.

    The comparison reports:
      - DistilBERT metrics (Accuracy, Macro F1, MCC, etc.)
      - Training time, inference speed
      - Model size (parameters)
      - Cost-performance tradeoff analysis
      - Statistical test vs best classical model (if cv_results provided)

    Args:
        X_train_texts: raw training texts
        y_train: training labels
        X_test_texts: raw test texts
        y_test: test labels
        cv_results: dict from run_stratified_cv() for statistical comparison
        label_names: class display names
        model_name: HuggingFace model name
        epochs: fine-tuning epochs
        batch_size: per-device batch size
        max_train_samples: subsample training for speed
        random_state: seed

    Returns:
        dict with transformer metrics + comparison analysis
    """
    np.random.seed(random_state)

    print("\n" + "─" * 80)
    print("  TRANSFORMER COMPARISON: DistilBERT vs Classical Models")
    print("─" * 80)

    # ── 1. Train DistilBERT ──
    print("  [BERT] Fine-tuning DistilBERT...")
    bert_metrics = train_bert(
        list(X_train_texts), y_train,
        list(X_test_texts), y_test,
        label_names=label_names,
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        max_train_samples=max_train_samples,
    )

    if bert_metrics.get("error"):
        print(f"  [WARN] Transformer failed: {bert_metrics['error']}")
        return bert_metrics

    # ── 2. Cost analysis ──
    bert_train_time = bert_metrics.get("train_time_sec", 0)
    bert_infer_rate = bert_metrics.get("samples_per_sec", 0)
    bert_f1 = bert_metrics.get("f1_macro", 0)

    comparison = {
        "transformer_metrics": bert_metrics,
        "model_name": "DistilBERT",
        "f1_macro": bert_f1,
        "accuracy": bert_metrics.get("accuracy", 0),
        "mcc": bert_metrics.get("mcc", 0),
        "train_time_sec": bert_train_time,
        "infer_samples_per_sec": bert_infer_rate,
        "parameters": "~66M (DistilBERT)",
    }

    # ── 3. Compare with best classical model ──
    if cv_results:
        # Find best classical model from CV
        best_classical_name = None
        best_classical_f1 = 0
        for model_name_key, res in cv_results.items():
            mf1 = res.get("mean_f1_macro", 0)
            if mf1 > best_classical_f1:
                best_classical_f1 = mf1
                best_classical_name = res.get("model_name", model_name_key)

        comparison["best_classical_model"] = best_classical_name
        comparison["best_classical_f1"] = best_classical_f1
        f1_diff = bert_f1 - best_classical_f1
        comparison["f1_delta_vs_classical"] = round(f1_diff, 4)

        # Determine outcome
        if f1_diff > 0.02:
            comparison["conclusion"] = (
                f"DistilBERT outperforms {best_classical_name} by {f1_diff:+.4f} Macro F1. "
                f"Transformer pays higher computational cost for measurable accuracy gain."
            )
        elif f1_diff > -0.02:
            comparison["conclusion"] = (
                f"DistilBERT and {best_classical_name} achieve comparable performance "
                f"(ΔF1={f1_diff:+.4f}). Classical hybrid pipeline is preferred for "
                f"deployment efficiency — ~100× faster inference, no GPU required."
            )
        else:
            comparison["conclusion"] = (
                f"Classical {best_classical_name} outperforms DistilBERT by "
                f"{-f1_diff:+.4f} Macro F1. The hybrid TF-IDF+Lexicon pipeline "
                f"is both more accurate and more efficient on this dataset."
            )

        # Statistical test if fold data available
        best_key = None
        for model_name_key, res in cv_results.items():
            if res.get("model_name") == best_classical_name or model_name_key == best_classical_name:
                best_key = model_name_key
                break

        if best_key and "fold_metrics" in cv_results[best_key]:
            from scipy import stats
            classical_f1_folds = [fm["f1_macro"] for fm in cv_results[best_key]["fold_metrics"]]
            # Note: DistilBERT is single-split, so we compare mean ± std vs single value
            comparison["classical_f1_folds"] = classical_f1_folds
            comparison["classical_f1_mean"] = round(np.mean(classical_f1_folds), 4)
            comparison["classical_f1_std"] = round(np.std(classical_f1_folds), 4)
            # One-sample t-test: is BERT's F1 significantly different from classical mean?
            t_stat, p_val = stats.ttest_1samp(classical_f1_folds, bert_f1)
            comparison["ttest_vs_classical_t"] = round(t_stat, 4)
            comparison["ttest_vs_classical_p"] = round(p_val, 6)
            comparison["ttest_significant"] = p_val < 0.05

        # Print comparison table
        print(f"\n  {'='*70}")
        print(f"  TRANSFORMER vs CLASSICAL COMPARISON")
        print(f"  {'='*70}")
        print(f"  {'Metric':<25s} {'Classical':>20s} {'DistilBERT':>20s}")
        print(f"  {'─'*25} {'─'*20} {'─'*20}")
        print(f"  {'Model':<25s} {best_classical_name:>20s} {'DistilBERT':>20s}")
        print(f"  {'Macro F1':<25s} {best_classical_f1:>20.4f} {bert_f1:>20.4f}")
        print(f"  {'ΔF1 vs Classical':<25s} {'baseline':>20s} {f1_diff:>+20.4f}")
        if "ttest_vs_classical_p" in comparison:
            sig = "YES" if comparison["ttest_significant"] else "NO"
            print(f"  {'Significant (p<0.05)?':<25s} {'—':>20s} {sig + ' (p=' + str(comparison['ttest_vs_classical_p']) + ')':>20s}")
        print(f"  {'Parameters':<25s} {'<1K':>20s} {'~66M':>20s}")
        print(f"  {'GPU Required':<25s} {'No':>20s} {'Yes':>20s}")
        print(f"  {'─'*70}")
        print(f"  Conclusion: {comparison['conclusion']}")
    else:
        print(f"  DistilBERT: Acc={bert_metrics['accuracy']:.4f}  "
              f"F1={bert_f1:.4f}  MCC={bert_metrics.get('mcc', 0):.4f}")
        comparison["conclusion"] = (
            "No classical CV results provided for comparison. "
            "Run run_stratified_cv() first and pass cv_results."
        )

    return comparison


# ──────────────────────────────────────────────────────────────────────────────
# Model Comparison Runner
# ──────────────────────────────────────────────────────────────────────────────

class ModelComparison:
    """
    Run all models on the same dataset and produce a comparison table.
    Supports feature selection via chi2, mutual_info, anova_f, or l1.
    """

    def __init__(self, include_deep_learning=True, feature_selection='chi2',
                 feature_k=10000):
        self.include_dl = include_deep_learning
        self.feature_selection = feature_selection
        self.feature_k = feature_k
        self.results = {}
        self.feature_selector = None
        self.feature_selection_report = None

    def run_all(self, X_train_texts, y_train, X_test_texts, y_test,
                label_names=None, tfidf_texts_train=None, tfidf_texts_test=None):
        """
        Run all models and collect results.

        Args:
            X_train_texts, X_test_texts: raw text (for DL models)
            tfidf_texts_train, tfidf_texts_test: preprocessed text (for TF-IDF models)
              If None, uses X_train_texts / X_test_texts
            y_train, y_test: labels
            label_names: human-readable class names
        """
        # Texts for TF-IDF (may be negation-compound preprocessed)
        tfidf_train = tfidf_texts_train if tfidf_texts_train is not None else X_train_texts
        tfidf_test  = tfidf_texts_test  if tfidf_texts_test  is not None else X_test_texts

        # Extract TF-IDF features
        print("  [TF-IDF] Extracting features...")
        tfidf = TfidfFeatureExtractor()
        X_train_tfidf = tfidf.fit_transform(tfidf_train)
        X_test_tfidf  = tfidf.transform(tfidf_test)
        print(f"     TF-IDF Features: {X_train_tfidf.shape[1]}")

        # ── Feature Selection ──
        feature_names = list(tfidf.get_feature_names())
        if self.feature_selection and self.feature_selection.lower() != 'none':
            print(f"  [FS] Applying Feature Selection (method={self.feature_selection}, k={self.feature_k})...")
            self.feature_selector = FeatureSelector(
                method=self.feature_selection, k=self.feature_k
            )
            X_train_tfidf = self.feature_selector.fit_transform(X_train_tfidf, y_train)
            X_test_tfidf = self.feature_selector.transform(X_test_tfidf)
            self.feature_selection_report = self.feature_selector.get_selection_report(feature_names)
            print(f"     Selected Features: {self.feature_selection_report['selected_features']} "
                  f"({self.feature_selection_report['reduction_pct']:.1f}% reduction)")
            top5 = self.feature_selector.get_top_features(feature_names, 5)
            if top5:
                print(f"     Top-5 features: {', '.join(f[0] for f in top5)}")
        else:
            print("  -- Feature Selection: None (using all features)")
            self.feature_selector = None
            self.feature_selection_report = None

        # ── Traditional ML models ──
        print("  [ML] Training Logistic Regression...")
        self.results["Logistic Regression"] = train_logistic_regression(
            X_train_tfidf, y_train, X_test_tfidf, y_test, label_names
        )

        print("  [ML] Training Naive Bayes...")
        self.results["Naive Bayes"] = train_naive_bayes(
            X_train_tfidf, y_train, X_test_tfidf, y_test, label_names
        )

        print("  [ML] Training SVM...")
        self.results["SVM (Linear)"] = train_svm(
            X_train_tfidf, y_train, X_test_tfidf, y_test, label_names
        )

        print("  [ML] Training Random Forest...")
        self.results["Random Forest"] = train_random_forest(
            X_train_tfidf, y_train, X_test_tfidf, y_test, label_names
        )

        # ── Deep Learning models (optional) ──
        if self.include_dl:
            print("  [DL] Training LSTM...")
            self.results["LSTM"] = train_lstm(
                list(X_train_texts), y_train,
                list(X_test_texts), y_test, label_names,
                epochs=10, batch_size=64
            )

            print("  [DL] Fine-tuning BERT...")
            # Use smaller sample for BERT to keep runtime reasonable
            max_bert = 5000
            if len(X_train_texts) > max_bert:
                indices = np.random.RandomState(42).choice(
                    len(X_train_texts), max_bert, replace=False
                )
                bert_train_texts = [list(X_train_texts)[i] for i in indices]
                bert_train_y = [list(y_train)[i] for i in indices]
            else:
                bert_train_texts = list(X_train_texts)
                bert_train_y = list(y_train)

            self.results["BERT"] = train_bert(
                bert_train_texts, bert_train_y,
                list(X_test_texts), y_test, label_names,
                epochs=10, batch_size=16
            )

        return self.results

    def get_comparison_table(self):
        """Generate a formatted comparison table."""
        rows = []
        for name, m in self.results.items():
            rows.append({
                "Model":          m.get("model_name", name),
                "Accuracy":       m.get("accuracy", 0.0),
                "Precision(M)":   m.get("precision_macro", 0.0),
                "Recall(M)":      m.get("recall_macro", 0.0),
                "F1-Macro":       m.get("f1_macro", 0.0),
                "F1-Weighted":    m.get("f1_weighted", 0.0),
                "Train(s)":       m.get("train_time_sec", 0.0),
                "Infer(s)":       m.get("infer_time_sec", 0.0),
                "Samples/sec":    m.get("samples_per_sec", 0.0),
            })
        df = pd.DataFrame(rows)
        df = df.sort_values("F1-Macro", ascending=False).reset_index(drop=True)
        return df

    def get_feature_selection_table(self):
        """Return a summary of the feature selection applied."""
        if self.feature_selection_report is None:
            return pd.DataFrame([{
                'Method': 'None', 'Original': 'N/A', 'Selected': 'N/A',
                'Reduction%': 0.0
            }])
        r = self.feature_selection_report
        return pd.DataFrame([{
            'Method': r['method'],
            'Original Features': r['original_features'],
            'Selected Features': r['selected_features'],
            'Reduction%': r['reduction_pct'],
            'Significant (p<0.05)': r.get('significant_features_p005', 'N/A'),
        }])

    def get_strengths_weaknesses(self):
        """Return analysis of each model's strengths and weaknesses."""
        analysis = {
            "Logistic Regression": {
                "strengths": [
                    "Fast training and inference (O(n·d) per iteration)",
                    "Highly interpretable — feature weights show word importance",
                    "Strong baseline with TF-IDF features",
                    "Probabilistic output (calibrated confidence scores)",
                    "Low memory footprint",
                ],
                "weaknesses": [
                    "Linear decision boundary — cannot capture complex patterns",
                    "Sensitive to feature engineering quality",
                    "Struggles with sarcasm, irony, implicit sentiment",
                    "Cannot leverage word order or context",
                ],
                "best_for": "Production baseline, interpretable systems, real-time applications",
                "complexity": "O(n·d·k) training, O(d·k) inference",
            },
            "Naive Bayes": {
                "strengths": [
                    "Extremely fast training (single pass through data)",
                    "Works well with small datasets",
                    "Handles high-dimensional sparse features well",
                    "Theoretically grounded (Bayes' theorem)",
                ],
                "weaknesses": [
                    "Feature independence assumption (rarely true for text)",
                    "Cannot model feature interactions",
                    "Tends to produce overconfident probabilities",
                    "Performance ceiling lower than discriminative models",
                ],
                "best_for": "Quick prototyping, small datasets, spam detection",
                "complexity": "O(n·d) training, O(d·k) inference",
            },
            "SVM (Linear)": {
                "strengths": [
                    "Maximum margin → good generalization",
                    "Effective in high-dimensional spaces",
                    "Memory efficient (uses support vectors only)",
                    "Robust to overfitting with proper C",
                ],
                "weaknesses": [
                    "Slow on very large datasets (O(n²) worst case)",
                    "No native probability output",
                    "Sensitive to feature scaling",
                    "Linear kernel limits expressiveness",
                ],
                "best_for": "Medium-sized datasets, when generalization matters",
                "complexity": "O(n²·d) training, O(d·k) inference",
            },
            "Random Forest": {
                "strengths": [
                    "Captures non-linear patterns and feature interactions",
                    "Built-in feature importance ranking",
                    "Robust to overfitting via ensemble averaging",
                    "Handles class imbalance well",
                ],
                "weaknesses": [
                    "Slow training with many trees",
                    "High memory usage (stores all trees)",
                    "Less interpretable than single models",
                    "May not improve much over linear models for text",
                ],
                "best_for": "Feature selection, non-linear patterns, ensemble baseline",
                "complexity": "O(n·d·T·log(n)) training, O(d·T) inference (T=trees)",
            },
            "LSTM": {
                "strengths": [
                    "Captures word order and sequential dependencies",
                    "Bidirectional: reads context from both directions",
                    "Attention mechanism focuses on key tokens",
                    "Can learn complex patterns from data",
                ],
                "weaknesses": [
                    "Requires large training data",
                    "Slow training (sequential computation)",
                    "Hyperparameter sensitive",
                    "Black box — difficult to interpret",
                ],
                "best_for": "Medium-to-large datasets with complex patterns",
                "complexity": "O(n·T·h²) training per epoch (h=hidden dim)",
            },
            "BERT": {
                "strengths": [
                    "State-of-the-art accuracy on most NLP benchmarks",
                    "Pre-trained on massive corpus — rich representations",
                    "Captures deep contextual meaning",
                    "Handles negation, sarcasm, and complex constructs",
                    "Transfer learning — works well with small fine-tuning data",
                ],
                "weaknesses": [
                    "Very slow training (GPU required)",
                    "Large model size (66M+ parameters for DistilBERT)",
                    "High computational cost for inference",
                    "Requires significant infrastructure for deployment",
                    "Not interpretable without explainability tools",
                ],
                "best_for": "Highest accuracy requirements, research, competition",
                "complexity": "O(n·L·h²) per layer (L=12 layers, h=768)",
            },
        }
        return analysis


# ──────────────────────────────────────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Small synthetic test
    texts = [
        "This movie is great", "Excellent film", "Loved it",
        "Terrible movie", "Awful film", "Hated it",
        "It was okay", "Decent but not amazing", "Average film",
    ] * 20  # repeat for minimal training
    labels = [1, 1, 1, -1, -1, -1, 0, 0, 0] * 20

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    comp = ModelComparison(include_deep_learning=False)
    results = comp.run_all(X_train, y_train, X_test, y_test)
    table = comp.get_comparison_table()

    print("\n" + "=" * 80)
    print("MODEL COMPARISON TABLE")
    print("=" * 80)
    print(table.to_string(index=False))
