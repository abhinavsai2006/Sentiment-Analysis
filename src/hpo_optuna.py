"""
Optuna-based hyperparameter optimization for sentiment pipelines.
"""

from __future__ import annotations
import os
import json
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from preprocessing import preprocess_for_tfidf


def optimize_logreg_tfidf(
    texts: List[str],
    labels: List,
    n_trials: int = 25,
    random_state: int = 42,
    n_jobs: int = 1,
    output_json_path: Optional[str] = None,
    output_trials_csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Optuna study for TF-IDF + LogisticRegression and return best config."""
    try:
        import optuna
    except Exception as e:
        return {"error": f"optuna unavailable: {e}"}

    y = np.array(labels)
    X = [preprocess_for_tfidf(str(t)) for t in texts]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    def objective(trial):
        max_features = trial.suggest_int("max_features", 5000, 30000, step=5000)
        ngram_hi = trial.suggest_int("ngram_hi", 1, 3)
        min_df = trial.suggest_int("min_df", 1, 4)
        c_val = trial.suggest_float("C", 1e-2, 20.0, log=True)
        class_weight = trial.suggest_categorical("class_weight", [None, "balanced"])

        pipe = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, ngram_hi),
                    min_df=min_df,
                    max_df=0.98,
                    sublinear_tf=True,
                    lowercase=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_val,
                    max_iter=3000,
                    class_weight=class_weight,
                    n_jobs=n_jobs,
                    random_state=random_state,
                ),
            ),
        ])

        scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro", n_jobs=n_jobs)
        return float(scores.mean())

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    result = {
        "best_score": float(study.best_value),
        "best_params": dict(study.best_trial.params),
        "n_trials": int(len(study.trials)),
    }

    trials_rows = []
    for t in study.trials:
        row = {"trial": t.number, "value": t.value}
        row.update(t.params)
        trials_rows.append(row)
    trials_df = pd.DataFrame(trials_rows).sort_values("value", ascending=False)

    if output_json_path:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    if output_trials_csv_path:
        os.makedirs(os.path.dirname(output_trials_csv_path), exist_ok=True)
        trials_df.to_csv(output_trials_csv_path, index=False)

    result["trials_df"] = trials_df
    return result
