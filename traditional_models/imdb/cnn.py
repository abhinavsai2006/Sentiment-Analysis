"""
Convolutional Neural Network (CNN) for IMDB Sentiment Analysis
===============================================================
Binary classification (Negative/Positive) using multi-kernel CNN
with kernel sizes 3, 4, 5 for n-gram feature extraction.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time, numpy as np
from utils import load_data, prepare_sequences, compute_all_metrics, save_report, print_summary

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

DATASET = 'imdb'
MODEL_NAME = 'CNN'
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 200


class SentimentModel(nn.Module):
    """Multi-kernel CNN: Embedding → Conv1d(k=3,4,5) → MaxPool → concat → FC"""

    def __init__(self, vocab_size, embed_dim=200, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Three parallel convolutional filters with different kernel sizes
        self.conv3 = nn.Conv1d(embed_dim, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(embed_dim, 128, kernel_size=4, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2)

        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(128 * 3, 128),   # 384 = 128 * 3 kernels
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        emb = self.embedding(x)           # (B, L, E)
        emb = emb.permute(0, 2, 1)        # (B, E, L) for Conv1d

        # Apply each conv filter + adaptive max pooling
        c3 = self.pool(torch.relu(self.conv3(emb))).squeeze(-1)  # (B, 128)
        c4 = self.pool(torch.relu(self.conv4(emb))).squeeze(-1)  # (B, 128)
        c5 = self.pool(torch.relu(self.conv5(emb))).squeeze(-1)  # (B, 128)

        # Concatenate all filter outputs
        cat = torch.cat([c3, c4, c5], dim=1)  # (B, 384)
        return self.fc(cat)


if __name__ == '__main__':
    if not HAS_TORCH:
        print('ERROR: PyTorch not installed')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load and prepare data
    texts, labels, label_names = load_data(DATASET)
    X_train, X_test, y_train, y_test, vocab, label2id, id2label = prepare_sequences(
        texts, labels, max_len=MAX_LEN
    )
    num_classes = len(label_names)

    # Create data loaders
    train_loader = DataLoader(
        TensorDataset(torch.LongTensor(X_train), torch.LongTensor(y_train)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.LongTensor(X_test), torch.LongTensor(y_test)),
        batch_size=BATCH_SIZE
    )

    # Initialize model, optimizer, loss
    model = SentimentModel(len(vocab), num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    print(f'Training {MODEL_NAME} for {EPOCHS} epochs...')
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f'  Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}')
    train_time = time.time() - t0

    # Evaluation
    model.eval()
    all_preds = []
    t0 = time.time()
    with torch.no_grad():
        for bx, by in test_loader:
            preds = model(bx.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
    infer_time = time.time() - t0

    # Metrics and report
    metrics = compute_all_metrics(y_test, np.array(all_preds), label_names)
    print_summary(MODEL_NAME, metrics, train_time)
    save_report(MODEL_NAME, DATASET, metrics,
        model_params={
            'embed_dim': 200, 'num_filters': 128,
            'kernel_sizes': [3, 4, 5], 'dropout': 0.4,
            'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
            'lr': 0.001, 'max_len': MAX_LEN
        },
        train_time=train_time, infer_time=infer_time,
        n_train=len(X_train), n_test=len(X_test),
        extra_info={'Vocab size': len(vocab), 'Device': str(device)})
