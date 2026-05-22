import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import numpy as np
from utils import load_data, basic_preprocess, compute_all_metrics, save_report, print_summary
from sklearn.model_selection import train_test_split

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

DATASET = 'airline'
MODEL_NAME = 'DistilBERT'
PRETRAINED = 'distilbert-base-uncased'
EPOCHS = 3
BATCH_SIZE = 16
MAX_LEN = 128
MAX_SAMPLES = 5000  # cap for transformer training

if __name__ == '__main__':
    if not HAS_TRANSFORMERS:
        print('ERROR: transformers/torch not installed. pip install torch transformers')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print(f'Loading {DATASET} dataset...')
    texts, labels, label_names = load_data(DATASET)
    # Cap samples for transformer
    if len(texts) > MAX_SAMPLES:
        import random
        random.seed(42)
        indices = random.sample(range(len(texts)), MAX_SAMPLES)
        texts = [texts[i] for i in indices]
        labels = [labels[i] for i in indices]
    print(f'Using {len(texts)} samples')

    num_classes = len(set(labels))
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)

    print(f'Loading tokenizer: {PRETRAINED}...')
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED)

    train_enc = tokenizer([str(t) for t in X_train], truncation=True, padding=True, max_length=MAX_LEN, return_tensors='pt')
    test_enc = tokenizer([str(t) for t in X_test], truncation=True, padding=True, max_length=MAX_LEN, return_tensors='pt')

    class SentimentDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: v[idx] for k, v in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_dataset = SentimentDataset(train_enc, y_train)
    test_dataset = SentimentDataset(test_enc, y_test)

    print(f'Loading model: {PRETRAINED}...')
    bert_model = AutoModelForSequenceClassification.from_pretrained(PRETRAINED, num_labels=num_classes)

    training_args = TrainingArguments(
        output_dir=f'./output_{DATASET}_{PRETRAINED.replace("/", "_")}',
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
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=bert_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
    )

    print(f'Training {MODEL_NAME}...')
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    t0 = time.time()
    predictions = trainer.predict(test_dataset)
    infer_time = time.time() - t0

    y_pred = np.argmax(predictions.predictions, axis=-1)

    metrics = compute_all_metrics(np.array(y_test), y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    save_report(MODEL_NAME, DATASET, metrics,
        model_params={'pretrained': PRETRAINED, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'max_len': MAX_LEN, 'lr': 2e-5},
        train_time=train_time, infer_time=infer_time,
        n_train=len(X_train), n_test=len(X_test),
        extra_info={'Pretrained model': PRETRAINED, 'Device': str(device), 'Max samples': MAX_SAMPLES})
