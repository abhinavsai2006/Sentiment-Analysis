# MODEL COMPARISON - IMDb Analysis - Research-Grade Preprocessing
import sys, os, time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif, f_classif

from research_bridge import (
    advanced_preprocess_text, get_scorer, rule_based_predict,
    run_ablation, print_preprocessing_report, get_preprocessing_info,
    run_feature_selection, get_feature_selection_report, compare_feature_selection_methods,
)

def load_data():
    path = os.path.join(os.path.dirname(__file__), 'data', 'IMDB Dataset.csv')
    if os.path.exists(path):
        df = pd.read_csv(path, nrows=5000)
        reviews = df['review'].tolist()
        labels = [2 if l == 'positive' else -2 for l in df['sentiment'].tolist()]
    else:
        import nltk
        nltk.download('movie_reviews', quiet=True)
        from nltk.corpus import movie_reviews
        fileids = movie_reviews.fileids()
        reviews = [movie_reviews.raw(fid) for fid in fileids]
        labels = [2 if fid.startswith('pos') else -2 for fid in fileids]
    return reviews, labels

if __name__ == '__main__':
    print_preprocessing_report()
    print('Loading IMDb dataset...')
    reviews, labels = load_data()
    print(f'Loaded {len(reviews)} reviews')
    print('Applying research-grade preprocessing...')
    preprocessed = [advanced_preprocess_text(str(r)) for r in reviews]
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,3), sublinear_tf=True, min_df=2, max_df=0.95)
    X = vectorizer.fit_transform(preprocessed)
    y = np.array(labels)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    _, raw_test, _, y_raw_test = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    feature_names = vectorizer.get_feature_names_out()
    # ── Feature Selection (Chi-Square) ──
    print('Applying Chi-Square feature selection...')
    k = min(10000, X_train.shape[1])
    X_train_fs, X_test_fs, fs_selector = run_feature_selection(X_train, X_test, y_train, method='chi2', k=k)
    fs_report = get_feature_selection_report(fs_selector, feature_names, top_n=20)
    print(f'  Selected {fs_report["n_selected"]} features from {X_train.shape[1]}')
    print(f'  Top-5 features: {[f[0] for f in fs_report["top_features"][:5]]}')
    X_train, X_test = X_train_fs, X_test_fs
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=42),
        'Naive Bayes': MultinomialNB(alpha=0.5),
        'SVM (Linear)': CalibratedClassifierCV(LinearSVC(max_iter=3000, class_weight='balanced', random_state=42), cv=3),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=30, class_weight='balanced', random_state=42, n_jobs=-1),
        'Decision Tree': DecisionTreeClassifier(max_depth=30, class_weight='balanced', random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }
    results = []
    print('\nEvaluating Rule-Based Scorer...')
    rb_preds, _ = rule_based_predict([str(t) for t in raw_test])
    rb_map = {1: 2, -1: -2, 0: 0}
    rb_mapped = [rb_map.get(p, 0) for p in rb_preds]
    rb_acc = accuracy_score(y_raw_test, rb_mapped)
    rb_p, rb_r, rb_f1, _ = precision_recall_fscore_support(y_raw_test, rb_mapped, average='macro', zero_division=0)
    results.append({'Model': 'Rule-Based (Lexicon+Negation+Emoji)', 'Accuracy': rb_acc, 'Precision': rb_p, 'Recall': rb_r, 'F1 Score': rb_f1, 'Time (s)': 0.0})
    for name, model in models.items():
        print(f'Training {name}...')
        t0 = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.time() - t0
        acc = accuracy_score(y_test, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
        results.append({'Model': name, 'Accuracy': acc, 'Precision': p, 'Recall': r, 'F1 Score': f1, 'Time (s)': elapsed})
        print(f'  {name}: Acc={acc:.4f}, F1={f1:.4f}')
    df_results = pd.DataFrame(results).sort_values('F1 Score', ascending=False).reset_index(drop=True)
    print('\n' + '='*100)
    print('MODEL COMPARISON TABLE - IMDb Sentiment Analysis')
    print('(All models use research-grade preprocessing: negation + emoji + punctuation + CAPS)')
    print('='*100)
    print(df_results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    best = df_results.iloc[0]
    print(f'\nBest Model: {best["Model"]} (F1={best["F1 Score"]:.4f})')
    print('\n' + '='*100)
    print('ABLATION STUDY')
    print('='*100)
    ablation_df = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(ablation_df.to_string(index=False))
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'research_output')
    os.makedirs(output_dir, exist_ok=True)
    df_results.to_csv(os.path.join(output_dir, 'comparison_table_imdb.csv'), index=False)
    ablation_df.to_csv(os.path.join(output_dir, 'ablation_study_imdb.csv'), index=False)
    # ── Feature Selection Comparison ──
    print('\n' + '='*100)
    print('FEATURE SELECTION COMPARISON')
    print('='*100)
    try:
        # Reload original (unselected) splits for fair comparison
        X_orig = vectorizer.fit_transform(preprocessed)
        X_tr_o, X_te_o, y_tr_o, y_te_o = train_test_split(X_orig, y, test_size=0.2, random_state=42)
        fs_df = compare_feature_selection_methods(X_tr_o, X_te_o, y_tr_o, y_te_o, feature_names, k=k)
        print(fs_df.to_string(index=False))
        fs_df.to_csv(os.path.join(output_dir, 'feature_selection_imdb.csv'), index=False)
    except Exception as e:
        print(f'  Feature selection comparison skipped: {e}')
    print('\nTop-20 Features (Chi-Square):')
    for i, (feat, score) in enumerate(fs_report['top_features'][:20], 1):
        print(f'  {i:2d}. {feat:<30s} score={score:.4f}')
    print('Results saved to research_output/')
