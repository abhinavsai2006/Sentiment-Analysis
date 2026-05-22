import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import numpy as np
from utils import load_data, prepare_sequences, compute_all_metrics, save_report, print_summary

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

DATASET = 'airline'
MODEL_NAME = 'ANN'
EPOCHS = 10
BATCH_SIZE = 64
MAX_LEN = 200


class ANNModel(nn.Module):
    """Simple feedforward neural network with mean-pooled embeddings."""
    def __init__(self, vocab_size, embed_dim=200, num_classes=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq_len, embed_dim)
        # Mean pool over sequence length (ignore padding zeros)
        mask = (x != 0).unsqueeze(-1).float()  # (batch, seq_len, 1)
        emb = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # (batch, embed_dim)
        return self.fc(emb)


if __name__ == '__main__':
    if not HAS_TORCH:
        print('ERROR: PyTorch not installed. pip install torch')
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print(f'Loading {DATASET} dataset...')
    texts, labels, label_names = load_data(DATASET)
    print(f'Loaded {len(texts)} samples')

    print('Preparing sequences...')
    X_train, X_test, y_train, y_test, vocab, label2id, id2label = prepare_sequences(texts, labels, max_len=MAX_LEN)
    num_classes = len(label_names)
    print(f'Vocab size: {len(vocab)}, Classes: {num_classes}')

    train_ds = TensorDataset(torch.LongTensor(X_train), torch.LongTensor(y_train))
    test_ds = TensorDataset(torch.LongTensor(X_test), torch.LongTensor(y_test))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = ANNModel(len(vocab), num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print(f'Training {MODEL_NAME}...')
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f'  Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}')
    train_time = time.time() - t0

    model.eval()
    all_preds = []
    t0 = time.time()
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            preds = model(batch_x).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
    infer_time = time.time() - t0

    metrics = compute_all_metrics(y_test, np.array(all_preds), label_names)
    print_summary(MODEL_NAME, metrics, train_time)

    save_report(MODEL_NAME, DATASET, metrics,
        model_params={'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'max_len': MAX_LEN, 'lr': 0.001,
                      'architecture': 'Embedding(200) -> MeanPool -> 512 -> 256 -> C'},
        train_time=train_time, infer_time=infer_time,
        n_train=len(X_train), n_test=len(X_test),
        extra_info={'Vocab size': len(vocab), 'Device': str(device)})
