import sys
sys.path.append('e:/S A/src')

from pipeline import load_twitter_large
from sklearn.model_selection import train_test_split
from ml_models import train_bert

texts, labels = load_twitter_large(max_samples=600)
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

metrics = train_bert(
    X_train, y_train, X_test, y_test,
    model_name='distilbert-base-uncased',
    epochs=2,
    batch_size=16,
    max_len=96,
    run_tag='twitter_stability',
)
print('STABILITY METRICS:', {k: v for k, v in metrics.items() if k != 'model_obj'})
