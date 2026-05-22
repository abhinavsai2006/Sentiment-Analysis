"""
================================================================================
RESEARCH CONFIGURATION SYSTEM
================================================================================
Centralised configuration for the entire research pipeline.
All hyperparameters, paths, seeds, and experimental settings in one place.

IEEE Requirement: All experimental parameters must be documented and
reproducible. This module serves as the single source of truth.
================================================================================
"""

import os
import yaml
import os
import sys
import locale
import subprocess
import logging

# ------------------------------------------------------------
# Global UTF-8 environment and stream configuration (Windows)
# ------------------------------------------------------------
# Ensure Python treats all I/O as UTF-8
os.environ.setdefault("PYTHONUTF8", "1")
# Reconfigure standard streams to use UTF-8 with replace on errors
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    # Fallback for environments where reconfigure is unavailable
    pass
# Override locale's preferred encoding to UTF-8
def _safe_getpreferredencoding(*args, **kwargs):
    return "UTF-8"

locale.getpreferredencoding = _safe_getpreferredencoding

# ------------------------------------------------------------
# Suppress verbose TensorFlow and absl logging (if TensorFlow is used)
# ------------------------------------------------------------
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # 0 = all logs, 1 = filter INFO, 2 = filter WARNING, 3 = filter ERROR

# ------------------------------------------------------------
# Monkey‑patch subprocess.run and subprocess.Popen to enforce UTF‑8 decoding
# ------------------------------------------------------------
_original_run = subprocess.run

def _patched_run(*args, **kwargs):
    # Ensure text mode with UTF‑8 and error replacement
    kwargs.setdefault("text", True)
    kwargs.setdefault("encoding", "utf-8")
    kwargs.setdefault("errors", "replace")
    return _original_run(*args, **kwargs)

subprocess.run = _patched_run

_original_popen = subprocess.Popen

def _patched_popen(*args, **kwargs):
    kwargs.setdefault("text", True)
    kwargs.setdefault("encoding", "utf-8")
    kwargs.setdefault("errors", "replace")
    return _original_popen(*args, **kwargs)

subprocess.Popen = _patched_popen

# ------------------------------------------------------------
# Existing logging configuration (unchanged beyond encoding)
# ------------------------------------------------------------
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging for the research pipeline.

    This function sets up a file handler with UTF‑8 encoding and a
    console handler. It is called early in the pipeline start‑up.
    """
    log_file = os.path.join(os.getenv("LOCALAPPDATA", "sentiment_research.log"))
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger = logging.getLogger("sentiment_research")
    logger.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

# ── Project Paths ──
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
DATA_DIR = os.path.join(PROJECT_ROOT, "datasets")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "research_output")
MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# Ensure directories exist
for _d in [OUTPUT_DIR, MODELS_DIR, LOGS_DIR]:
    os.makedirs(_d, exist_ok=True)


@dataclass
class SeedConfig:
    """Reproducibility seeds."""
    random_seed: int = 42
    numpy_seed: int = 42
    torch_seed: int = 42
    python_hash_seed: str = "42"


@dataclass
class PreprocessingConfig:
    """Preprocessing pipeline parameters."""
    negation_window: int = 4
    negation_damping: float = 0.9
    intensifier_boost: float = 1.3
    diminisher_factor: float = 0.7
    caps_boost: float = 1.5
    elongation_boost: float = 1.3
    punct_max_boost: float = 1.6
    use_lemmatisation: bool = True
    use_sentence_boundary: bool = True
    min_token_length: int = 1
    max_token_length: int = 50


@dataclass
class ScoringConfig:
    """Rule-based scoring engine parameters."""
    threshold: float = 0.5
    confidence_scale: float = 5.0
    length_normalisation: bool = True  # NEW: sqrt(n) normalisation
    normalisation_method: str = "sqrt"  # "sqrt", "linear", "log"


@dataclass
class TfidfConfig:
    """TF-IDF feature extraction parameters."""
    max_features: int = 20000
    ngram_range: tuple = (1, 3)
    sublinear_tf: bool = True
    min_df: int = 2
    max_df: float = 0.95


@dataclass
class FeatureSelectionConfig:
    """Feature selection parameters."""
    method: str = "chi2"  # chi2, mutual_info, anova_f, l1
    top_k: int = 10000
    svd_components: int = 300


@dataclass
class ClassicalMLConfig:
    """Classical ML model hyperparameters."""
    lr_C: float = 1.0
    lr_max_iter: int = 2000
    svm_C: float = 1.0
    svm_max_iter: int = 3000
    rf_n_estimators: int = 200
    rf_max_depth: int = 30
    nb_alpha: float = 0.5
    class_weight: str = "balanced"
    enable_tuning: bool = True
    tuning_n_iter: int = 30  # RandomizedSearchCV iterations


@dataclass
class DeepLearningConfig:
    """Deep learning hyperparameters."""
    # LSTM
    lstm_embedding_dim: int = 200
    lstm_hidden_dim: int = 256
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.4
    lstm_max_len: int = 256
    lstm_lr: float = 2e-3
    lstm_epochs: int = 12
    lstm_batch_size: int = 64
    lstm_patience: int = 4
    rnn_epochs: int = 12
    rnn_batch_size: int = 64
    # BERT
    bert_model_name: str = "distilbert-base-uncased"
    bert_max_len: int = 128
    bert_lr: float = 2e-5
    bert_epochs: int = 5  # per-backbone epochs when not in full mode
    bert_epochs_full: int = 6
    bert_batch_size: int = 16
    bert_warmup_ratio: float = 0.1
    bert_weight_decay: float = 0.01
    bert_max_train_samples: int = 12000
    bert_max_train_samples_full: int = 20000
    transformer_subset_cap: int = 12000
    transformer_subset_cap_full: int = 20000
    lga_epochs: int = 4
    lga_epochs_full: int = 6
    # RTX 3050-class laptop stability (sequential transformers, 4GB VRAM)
    transformer_inter_run_sleep_sec: float = 12.0
    transformer_max_length_cap: int = 128
    heavy_transformer_max_batch: int = 2
    safe_transformer_max_batch: int = 4


@dataclass
class EvaluationConfig:
    """Evaluation and statistical testing parameters."""
    cv_folds: int = 5
    test_size: float = 0.2
    alpha: float = 0.05  # significance level
    bootstrap_n_iterations: int = 1000
    bootstrap_ci_level: float = 0.95
    use_bonferroni: bool = True
    use_friedman_nemenyi: bool = True
    use_effect_sizes: bool = True


@dataclass
class ExperimentConfig:
    """Master experiment configuration."""
    seed: SeedConfig = field(default_factory=SeedConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    tfidf: TfidfConfig = field(default_factory=TfidfConfig)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    classical_ml: ClassicalMLConfig = field(default_factory=ClassicalMLConfig)
    deep_learning: DeepLearningConfig = field(default_factory=DeepLearningConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def save(self, path: str) -> None:
        """Save config to YAML."""
        import dataclasses
        def _to_dict(obj):
            if dataclasses.is_dataclass(obj):
                return {k: _to_dict(v) for k, v in dataclasses.asdict(obj).items()}
            return obj
        with open(path, "w") as f:
            yaml.dump(_to_dict(self), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        """Load config from YAML."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(
            seed=SeedConfig(**data.get("seed", {})),
            preprocessing=PreprocessingConfig(**data.get("preprocessing", {})),
            scoring=ScoringConfig(**data.get("scoring", {})),
            tfidf=TfidfConfig(**{k: tuple(v) if k == "ngram_range" else v
                                 for k, v in data.get("tfidf", {}).items()}),
            feature_selection=FeatureSelectionConfig(**data.get("feature_selection", {})),
            classical_ml=ClassicalMLConfig(**data.get("classical_ml", {})),
            deep_learning=DeepLearningConfig(**data.get("deep_learning", {})),
            evaluation=EvaluationConfig(**data.get("evaluation", {})),
        )


# ── Global default config instance ──
CONFIG = ExperimentConfig()


def setup_seeds(cfg: SeedConfig = CONFIG.seed) -> None:
    """Set all random seeds for full reproducibility."""
    import random
    import numpy as np
    os.environ["PYTHONHASHSEED"] = cfg.python_hash_seed
    random.seed(cfg.random_seed)
    np.random.seed(cfg.numpy_seed)
    try:
        import torch
        torch.manual_seed(cfg.torch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.torch_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging for the research pipeline."""
    log_file = os.path.join(LOGS_DIR, "pipeline.log")
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # File handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    fh.setLevel(logging.DEBUG)
    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(level)
    # Root logger
    logger = logging.getLogger("sentiment_research")
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger
