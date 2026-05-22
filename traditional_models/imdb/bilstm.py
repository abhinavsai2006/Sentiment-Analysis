"""
Bidirectional LSTM with Attention for IMDB Sentiment Analysis
==============================================================
Binary classification (Negative/Positive) using a 2-layer BiLSTM
with soft attention mechanism for weighted sequence aggregation.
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
MODEL_NAME = 'BiLSTM'
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 200


class SentimentModel(nn.Module):
    """BiLSTM + Attention: Embedding → BiLSTM → Attention → FC layers"""

    def __init__(self, vocab_size, embed_dim=200, hidden_dim=256,
                 num_layers=2, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=0.4
        )
        # Attention layer: maps BiLSTM output (hidden_dim*2) to a single score
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        emb = self.embedding(x)                          # (B, L, E)
        output, _ = self.lstm(emb)                       # (B, L, H*2)

        # Attention mechanism
        attn_scores = self.attention(output).squeeze(-1) # (B, L)
        attn_weights = torch.softmax(attn_scores, dim=1) # (B, L)
        context = torch.bmm(
            attn_weights.unsqueeze(1), output            # (B, 1, L) x (B, L, H*2)
        ).squeeze(1)                                     # (B, H*2)

        return self.fc(context)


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
            'embed_dim': 200, 'hidden_dim': 256, 'num_layers': 2,
            'bidirectional': True, 'attention': True,
            'dropout': 0.4, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
            'lr': 0.001, 'max_len': MAX_LEN
        },
        train_time=train_time, infer_time=infer_time,
        n_train=len(X_train), n_test=len(X_test),
        extra_info={'Vocab size': len(vocab), 'Device': str(device)})
