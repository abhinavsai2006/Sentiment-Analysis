import sys
sys.path.append('e:/S A/src')
from lexicon_guided_attention import train_lga_model

# Larger synthetic dataset to satisfy stratified split
pos_examples = ["I love this movie"] * 10
neg_examples = ["I hate this product"] * 10
X_train = pos_examples[:8] + neg_examples[:8]
y_train = ["pos"]*8 + ["neg"]*8
X_test = pos_examples[8:] + neg_examples[8:]
y_test = ["pos"]*2 + ["neg"]*2

metrics = train_lga_model(
    X_train, y_train, X_test, y_test,
    model_name='distilbert-base-uncased',
    epochs=1,
    batch_size=4,
    lr=2e-5,
    lambda_init=0.05,
    max_len=32,
    peft_config=None,
)
print('Smoke run metrics:', {k: v for k, v in metrics.items() if k!='model_obj'})
