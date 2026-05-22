"""
================================================================================
McNemar's Test & Bootstrap Confidence Intervals for Manuscript Tables
================================================================================

Provides helper functions to:
1. Compute McNemar's test p-values between all model pairs
2. Generate bootstrap confidence intervals per metric
3. Export results as JSON for paper tables
4. Format significance markers (†, ‡) for LaTeX

IEEE Justification:
  - McNemar's test compares classification agreement on the same test set
  - Bootstrap CIs quantify metric uncertainty without parametric assumptions
  - Holm-Bonferroni correction controls family-wise error rate across pairs
================================================================================
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef


def mcnemar_test(
    y_pred_a: List[int],
    y_pred_b: List[int],
    y_true: List[int],
) -> Dict[str, Any]:
    """
    Compute McNemar's χ² test between two prediction vectors.
    
    Returns:
        {
          'chi2': float,
          'p_value': float,
          'significant': bool,
          'b': int,  # A correct, B wrong
          'c': int,  # A wrong, B correct
        }
    """
    correct_a = np.array(y_pred_a) == np.array(y_true)
    correct_b = np.array(y_pred_b) == np.array(y_true)
    
    b = np.sum((correct_a) & (~correct_b))
    c = np.sum((~correct_a) & (correct_b))
    
    if b + c > 0:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1.0 - stats.chi2.cdf(chi2, df=1)
    else:
        chi2 = 0.0
        p_value = 1.0
    
    return {
        'chi2': round(float(chi2), 4),
        'p_value': round(float(p_value), 6),
        'significant': p_value < 0.05,
        'b': int(b),
        'c': int(c),
    }


def bootstrap_ci(
    y_true: List[int],
    y_pred: List[int],
    metric_fn: str = 'f1_macro',
    n_iterations: int = 1000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Compute bootstrap confidence interval for a metric.
    
    Returns:
        {
          'point_estimate': float,
          'ci_lower': float,
          'ci_upper': float,
          'ci_width': float,
          'std': float,
        }
    """
    rng = np.random.RandomState(random_state)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    
    metric_fns = {
        'accuracy': lambda yt, yp: accuracy_score(yt, yp),
        'f1_macro': lambda yt, yp: f1_score(yt, yp, average='macro', zero_division=0),
        'f1_weighted': lambda yt, yp: f1_score(yt, yp, average='weighted', zero_division=0),
        'mcc': lambda yt, yp: matthews_corrcoef(yt, yp),
    }
    fn = metric_fns.get(metric_fn, metric_fns['f1_macro'])
    
    point_est = fn(y_true, y_pred)
    
    boot_scores = []
    for _ in range(n_iterations):
        idx = rng.randint(0, n, size=n)
        try:
            s = fn(y_true[idx], y_pred[idx])
            boot_scores.append(s)
        except (ValueError, ZeroDivisionError):
            continue
    
    boot_scores = np.array(boot_scores)
    alpha = 1 - ci_level
    ci_lower = float(np.percentile(boot_scores, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_scores, 100 * (1 - alpha / 2)))
    
    return {
        'point_estimate': round(point_est, 4),
        'ci_lower': round(ci_lower, 4),
        'ci_upper': round(ci_upper, 4),
        'ci_width': round(ci_upper - ci_lower, 4),
        'std': round(float(np.std(boot_scores)), 4),
    }


def holm_bonferroni_correction(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Apply Holm-Bonferroni step-down procedure.
    
    Returns:
        {
          'comparisons': [
            {'name': str, 'p_raw': float, 'p_adjusted': float, 'significant': bool}
          ]
        }
    """
    names = list(p_values.keys())
    raw_ps = np.array([p_values[n] for n in names])
    k = len(raw_ps)
    
    sorted_idx = np.argsort(raw_ps)
    sorted_names = [names[i] for i in sorted_idx]
    sorted_ps = raw_ps[sorted_idx]
    
    results = []
    for rank, (name, p) in enumerate(zip(sorted_names, sorted_ps)):
        adj_alpha = alpha / (k - rank)
        adj_p = min(p * (k - rank), 1.0)
        results.append({
            'name': name,
            'p_raw': round(float(p), 6),
            'p_adjusted': round(float(adj_p), 6),
            'significant': p < adj_alpha,
            'rank': int(rank + 1),
        })
    
    return {'comparisons': results}


def format_significance_marker(
    p_value: float,
    symbol_style: str = 'dagger',  # 'dagger', 'asterisk'
) -> str:
    """
    Convert p-value to LaTeX significance marker.
    
    symbol_style='dagger':
      p < 0.05  → †
      p < 0.01  → ‡
      
    symbol_style='asterisk':
      p < 0.05  → *
      p < 0.01  → **
      p < 0.001 → ***
    """
    if symbol_style == 'dagger':
        if p_value < 0.01:
            return r'$\ddagger$'
        elif p_value < 0.05:
            return r'$\dagger$'
    elif symbol_style == 'asterisk':
        if p_value < 0.001:
            return r'***'
        elif p_value < 0.01:
            return r'**'
        elif p_value < 0.05:
            return r'*'
    return ''


def generate_mcnemar_matrix(
    model_predictions: Dict[str, Tuple[List[int], List[int]]],
    dataset_name: str = 'IMDb',
    alpha: float = 0.05,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate full pairwise McNemar matrix for all models.
    
    Args:
        model_predictions: dict mapping model_name → (y_pred, y_true)
        dataset_name: name of dataset for reporting
        alpha: significance level
        output_path: if provided, saves JSON to this path
        
    Returns:
        dict with matrix, raw_p_values, holm_corrected, summary
    """
    model_names = list(model_predictions.keys())
    n_models = len(model_names)
    
    # Initialize matrix
    chi2_matrix = np.zeros((n_models, n_models))
    p_matrix = np.ones((n_models, n_models))
    raw_p_values = {}
    pairwise_results = {}
    
    for i in range(n_models):
        for j in range(n_models):
            if i == j:
                p_matrix[i, j] = 1.0
                chi2_matrix[i, j] = 0.0
                continue
            
            y_pred_i, y_true_i = model_predictions[model_names[i]]
            y_pred_j, y_true_j = model_predictions[model_names[j]]
            
            result = mcnemar_test(y_pred_i, y_pred_j, y_true_i)
            chi2_matrix[i, j] = result['chi2']
            p_matrix[i, j] = result['p_value']
            
            pair_key = f"{model_names[i]} vs {model_names[j]}"
            raw_p_values[pair_key] = result['p_value']
            pairwise_results[pair_key] = result
    
    # Apply Holm-Bonferroni correction
    holm = holm_bonferroni_correction(raw_p_values, alpha)
    
    summary = {
        'dataset': dataset_name,
        'n_models': n_models,
        'model_names': model_names,
        'alpha': alpha,
        'n_pairwise_comparisons': (n_models * (n_models - 1)) // 2,
        'significant_pairs': sum(1 for p in pairwise_results.values() if p['significant']),
    }
    
    output_dict = {
        'summary': summary,
        'pairwise_results': pairwise_results,
        'holm_bonferroni_correction': holm,
        'chi2_matrix': chi2_matrix.tolist(),
        'p_matrix': p_matrix.tolist(),
    }
    
    if output_path:
        with open(output_path, 'w') as f:
            json.dump(output_dict, f, indent=2)
        print(f"[INFO] McNemar matrix saved to {output_path}")
    
    return output_dict
