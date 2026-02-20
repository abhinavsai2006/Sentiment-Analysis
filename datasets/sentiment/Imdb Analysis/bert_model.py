# BERT Sentiment Analysis Model
# Uses research-grade preprocessing for comparison, plus transformer fine-tuning.

import sys, os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, f1_score

# Import research-grade preprocessing
from research_bridge import (
    advanced_preprocess_text, get_scorer, rule_based_predict,
    run_ablation, run_error_analysis, print_preprocessing_report, get_preprocessing_info,
)

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    _HAS_BERT = True
except ImportError:
    _HAS_BERT = False
    print("WARNING: torch/transformers not installed. Install with: pip install torch transformers")


def load_data():
    """Load IMDB dataset."""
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



if __name__ == "__main__":
    print_preprocessing_report()

    if not _HAS_BERT:
        print("ERROR: PyTorch and/or transformers not installed.")
        sys.exit(1)

    print("Loading dataset...")
    reviews, labels = load_data()
    print(f"Loaded {len(reviews)} reviews")

    # Use subset for BERT (resource-intensive)
    max_bert = min(3000, len(reviews))
    reviews = reviews[:max_bert]
    labels = labels[:max_bert]

    unique_labels = sorted(set(labels))
    label2id = {l: i for i, l in enumerate(unique_labels)}
    id2label = {i: l for l, i in label2id.items()}
    num_classes = len(unique_labels)
    y_encoded = [label2id[l] for l in labels]

    X_train, X_test, y_train, y_test = train_test_split(
        reviews, y_encoded, test_size=0.2, random_state=42
    )

    model_name = "distilbert-base-uncased"
    print(f"Loading tokenizer: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_enc = tokenizer([str(t) for t in X_train], truncation=True, padding=True, max_length=128, return_tensors="pt")
    test_enc = tokenizer([str(t) for t in X_test], truncation=True, padding=True, max_length=128, return_tensors="pt")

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

    train_dataset = SentimentDataset(train_enc, y_train)
    test_dataset = SentimentDataset(test_enc, y_test)

    print(f"Loading model: {model_name} ({num_classes} classes)...")
    bert_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)

    training_args = TrainingArguments(
        output_dir="./bert_output", num_train_epochs=3,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        warmup_ratio=0.1, weight_decay=0.01, learning_rate=2e-5,
        logging_steps=50, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1",
        report_to="none", dataloader_num_workers=0,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"f1": f1_score(labels, preds, average="macro"), "accuracy": accuracy_score(labels, preds)}

    trainer = Trainer(
        model=bert_model, args=training_args,
        train_dataset=train_dataset, eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    print("Training BERT...")
    trainer.train()

    predictions = trainer.predict(test_dataset)
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_pred_orig = [id2label[p] for p in y_pred]
    y_test_orig = [id2label[l] for l in y_test]

    accuracy = accuracy_score(y_test_orig, y_pred_orig)

    print("\n" + "=" * 80)
    print("BERT (DistilBERT) MODEL -- DETAILED REPORT")
    print("=" * 80)

    info = get_preprocessing_info()
    print("\nResearch-Grade Preprocessing Applied:")
    for feat in info["features"]:
        print(f"  [+] {feat}")

    print(f"\nOverall Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_orig, y_pred_orig, labels=[-2, 2]))

    # Rule-based comparison
    print("\n" + "-" * 80)
    print("RULE-BASED vs BERT COMPARISON")
    print("-" * 80)
    _, raw_test, _, y_test_raw = train_test_split(reviews, labels, test_size=0.2, random_state=42)
    rb_preds, _ = rule_based_predict([str(t) for t in raw_test])
    rb_label_map = {1: max([-2, 2]), -1: min([-2, 2]), 0: 0}
    rb_preds_mapped = [rb_label_map.get(p, 0) for p in rb_preds]
    rb_acc = accuracy_score(y_test_raw, rb_preds_mapped)
    print(f"  Rule-Based Accuracy: {rb_acc:.4f}")
    print(f"  BERT Accuracy:       {accuracy:.4f}")
    print(f"  Improvement:         {accuracy - rb_acc:+.4f}")

    # Ablation study
    print("\n" + "-" * 80)
    print("ABLATION STUDY")
    print("-" * 80)
    ablation_df = run_ablation([str(t) for t in reviews], labels, max_samples=2000)
    print(ablation_df.to_string(index=False))

    # Feature Selection Comparison (TF-IDF based, for research comparison)
    print("\n" + "-" * 80)
    print("FEATURE SELECTION COMPARISON (TF-IDF baseline)")
    print("-" * 80)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from research_bridge import run_feature_selection, get_feature_selection_report, compare_feature_selection_methods
        preprocessed = [advanced_preprocess_text(str(r)) for r in reviews]
        vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,3), sublinear_tf=True, min_df=2, max_df=0.95)
        X_tfidf = vectorizer.fit_transform(preprocessed)
        y_tfidf = np.array(labels)
        feature_names = vectorizer.get_feature_names_out()
        from sklearn.model_selection import train_test_split as tts
        X_tr, X_te, y_tr, y_te = tts(X_tfidf, y_tfidf, test_size=0.2, random_state=42)
        k = min(10000, X_tr.shape[1])
        fs_df = compare_feature_selection_methods(X_tr, X_te, y_tr, y_te, feature_names, k=k)
        print(fs_df.to_string(index=False))
        _, _, fs_sel = run_feature_selection(X_tr, X_te, y_tr, method='chi2', k=k)
        fs_rpt = get_feature_selection_report(fs_sel, feature_names, top_n=20)
        print("\nTop-20 Features (Chi-Square):")
        for i, (feat, score) in enumerate(fs_rpt['top_features'][:20], 1):
            print(f"  {i:2d}. {feat:<30s} score={score:.4f}")
    except Exception as e:
        print(f"  Feature selection comparison skipped: {e}")
