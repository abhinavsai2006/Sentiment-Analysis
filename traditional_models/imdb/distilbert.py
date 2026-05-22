"""
DistilBERT for IMDB Sentiment Analysis
=======================================
Binary classification (Negative/Positive) using the
distilbert-base-uncased pretrained transformer model.
Fine-tuned with HuggingFace Trainer API.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, numpy as np
from utils import load_data, compute_all_metrics, save_report, print_summary
from sklearn.model_selection import train_test_split

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    HAS = True
except ImportError:
    HAS = False

DATASET = 'imdb'
MODEL_NAME = 'DistilBERT'
PRETRAINED = 'distilbert-base-uncased'
EPOCHS = 3
BATCH_SIZE = 16
MAX_LEN = 128
MAX_SAMPLES = 5000

if __name__ == '__main__':
    if not HAS:
        print('ERROR: Install torch transformers')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data with optional subsampling for speed
    texts, labels, label_names = load_data(DATASET)
    if len(texts) > MAX_SAMPLES:
        import random
        random.seed(42)
        idx = random.sample(range(len(texts)), MAX_SAMPLES)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]
    num_classes = len(set(labels))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)
    train_enc = tokenizer(
        [str(t) for t in X_train], truncation=True, padding=True,
        max_length=MAX_LEN, return_tensors='pt'
    )
    test_enc = tokenizer(
        [str(t) for t in X_test], truncation=True, padding=True,
        max_length=MAX_LEN, return_tensors='pt'
    )

    # Dataset class
    class DS(torch.utils.data.Dataset):
        def __init__(s, e, l):
            s.e, s.l = e, l
        def __len__(s):
            return len(s.l)
        def __getitem__(s, i):
            item = {k: v[i] for k, v in s.e.items()}
            item['labels'] = torch.tensor(s.l[i], dtype=torch.long)
            return item

    train_ds, test_ds = DS(train_enc, y_train), DS(test_enc, y_test)

    # Load pretrained model
    model = AutoModelForSequenceClassification.from_pretrained(
        PRETRAINED, num_labels=num_classes
    )

    # Training arguments
    args = TrainingArguments(
        output_dir=f'./out_{DATASET}_{PRETRAINED.replace("/", "_")}',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        warmup_ratio=0.1,
        weight_decay=0.01,
        learning_rate=2e-5,
        logging_steps=50,
        save_strategy='no',
        report_to='none',
        fp16=(device.type == 'cuda'),
        dataloader_num_workers=0
    )

    # Train
    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=test_ds
    )
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    # Predict
    t0 = time.time()
    preds = trainer.predict(test_ds)
    infer_time = time.time() - t0
    y_pred = np.argmax(preds.predictions, axis=-1)

    # Evaluate and save
    metrics = compute_all_metrics(np.array(y_test), y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)
    save_report(MODEL_NAME, DATASET, metrics,
        model_params={
            'pretrained': PRETRAINED, 'epochs': EPOCHS,
            'batch_size': BATCH_SIZE, 'max_len': MAX_LEN, 'lr': 2e-5
        },
        train_time=train_time, infer_time=infer_time,
        n_train=len(X_train), n_test=len(X_test),
        extra_info={'Pretrained': PRETRAINED, 'Device': str(device)})
