"""
DistilBERT — Twitter Sentiment Analysis
=======================================
Pretrained: distilbert-base-uncased
Fine-tuning: BATCH_SIZE=16, EPOCHS=3, MAX_SAMPLES=5000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from utils import load_data, compute_all_metrics, save_report, print_summary
from sklearn.model_selection import train_test_split

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import Trainer, TrainingArguments
    HAS = True
except ImportError:
    HAS = False

DATASET = 'twitter'
MODEL_NAME = 'DistilBERT'
PRETRAINED = 'distilbert-base-uncased'
BATCH_SIZE = 16
EPOCHS = 3
MAX_LEN = 256
MAX_SAMPLES = 5000


class SentimentDataset(torch.utils.data.Dataset):
    """Simple dataset wrapper for transformer tokenized inputs."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


if __name__ == '__main__':
    if not HAS:
        print('ERROR: Install transformers and torch: pip install torch transformers')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    texts, labels, label_names = load_data(DATASET)
    num_classes = len(label_names)

    # Subsample if dataset is large
    if len(texts) > MAX_SAMPLES:
        texts, _, labels, _ = train_test_split(
            texts, labels, train_size=MAX_SAMPLES,
            stratify=labels, random_state=42
        )
        print(f'Subsampled to {MAX_SAMPLES} examples')

    # Train/test split
    train_texts, test_texts, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
    train_enc = tokenizer(train_texts, truncation=True, padding=True,
                          max_length=MAX_LEN, return_tensors='pt')
    test_enc = tokenizer(test_texts, truncation=True, padding=True,
                          max_length=MAX_LEN, return_tensors='pt')

    train_dataset = SentimentDataset(train_enc, y_train)
    test_dataset = SentimentDataset(test_enc, y_test)

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED, num_labels=num_classes
    )

    # Training arguments
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'distilbert_output')
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy='epoch',
        save_strategy='no',
        logging_steps=50,
        load_best_model_at_end=False,
        report_to='none',
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
    )

    # Train
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    # Predict
    t0 = time.time()
    preds_output = trainer.predict(test_dataset)
    infer_time = time.time() - t0

    y_pred = np.argmax(preds_output.predictions, axis=1)

    # Evaluate
    metrics = compute_all_metrics(y_test, y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    # Save report
    save_report(
        MODEL_NAME, DATASET, metrics,
        model_params={'pretrained': PRETRAINED, 'epochs': EPOCHS,
                      'batch_size': BATCH_SIZE, 'max_len': MAX_LEN,
                      'max_samples': MAX_SAMPLES},
        train_time=train_time,
        infer_time=infer_time,
        n_train=len(train_texts),
        n_test=len(test_texts),
        extra_info={'device': str(device), 'num_classes': num_classes}
    )

    # Cleanup output dir
    import shutil
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir, ignore_errors=True)
