"""
CNN — Stock Sentiment Analysis
=================================
Architecture: Embedding(V,200) → Conv1d(200,128,k=3) + Conv1d(200,128,k=4)
              + Conv1d(200,128,k=5) → MaxPool each → cat → FC(384,128)
              → ReLU → Drop(0.4) → FC(128,C)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from utils import load_data, prepare_sequences, compute_all_metrics, save_report, print_summary

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

DATASET = 'stock'
MODEL_NAME = 'CNN'
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 200


class SentimentModel(nn.Module):
    """Multi-kernel CNN for text classification."""

    def __init__(self, vocab_size, embed_dim, num_classes, num_filters=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv3 = nn.Conv1d(embed_dim, num_filters, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(embed_dim, num_filters, kernel_size=4, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, num_filters, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(num_filters * 3, 128)   # 384 → 128
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.4)

    def forward(self, x):
        emb = self.embedding(x)                       # (batch, seq, 200)
        emb = emb.permute(0, 2, 1)                    # (batch, 200, seq) for Conv1d

        c3 = self.relu(self.conv3(emb))               # (batch, 128, seq)
        c4 = self.relu(self.conv4(emb))               # (batch, 128, seq')
        c5 = self.relu(self.conv5(emb))               # (batch, 128, seq'')

        # Global max pooling over sequence dimension
        p3 = c3.max(dim=2)[0]                         # (batch, 128)
        p4 = c4.max(dim=2)[0]
        p5 = c5.max(dim=2)[0]

        cat = torch.cat([p3, p4, p5], dim=1)          # (batch, 384)
        out = self.drop(self.relu(self.fc1(cat)))
        out = self.fc2(out)
        return out


if __name__ == '__main__':
    if not HAS_TORCH:
        print('ERROR: PyTorch not found. Install with: pip install torch')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    texts, labels, label_names = load_data(DATASET)
    X_train, X_test, y_train, y_test, vocab, l2i, i2l = prepare_sequences(
        texts, labels, max_len=MAX_LEN
    )
    num_classes = len(label_names)
    vocab_size = len(vocab)

    # Create DataLoaders
    train_ds = TensorDataset(
        torch.LongTensor(X_train), torch.LongTensor(y_train)
    )
    test_ds = TensorDataset(
        torch.LongTensor(X_test), torch.LongTensor(y_test)
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Build model
    model = SentimentModel(vocab_size, 200, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Train
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_ds)
        print(f'  Epoch {epoch+1}/{EPOCHS} — loss: {avg_loss:.4f}')
    train_time = time.time() - t0

    # Predict
    model.eval()
    all_preds = []
    t0 = time.time()
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
    infer_time = time.time() - t0
    y_pred = np.array(all_preds)

    # Evaluate
    metrics = compute_all_metrics(y_test, y_pred, label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    # Save report
    save_report(
        MODEL_NAME, DATASET, metrics,
        model_params={'embed_dim': 200, 'num_filters': 128,
                      'kernel_sizes': [3, 4, 5], 'dropout': 0.4,
                      'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
                      'max_len': MAX_LEN, 'lr': 1e-3},
        train_time=train_time,
        infer_time=infer_time,
        n_train=len(X_train),
        n_test=len(X_test),
        extra_info={'vocab_size': vocab_size, 'device': str(device)}
    )
