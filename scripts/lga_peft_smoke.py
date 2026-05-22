import sys
sys.path.append('e:/S A/src')

from lexicon_guided_attention import train_lga_model_with_peft

# Synthetic balanced dataset for split stability
pos_examples = ["I love this movie"] * 12
neg_examples = ["I hate this product"] * 12
X_train = pos_examples[:10] + neg_examples[:10]
y_train = ["pos"] * 10 + ["neg"] * 10
X_test = pos_examples[10:] + neg_examples[10:]
y_test = ["pos"] * 2 + ["neg"] * 2

metrics = train_lga_model_with_peft(
    X_train_texts=X_train,
    y_train=y_train,
    X_test_texts=X_test,
    y_test=y_test,
    model_name='distilbert-base-uncased',
    epochs=1,
    batch_size=4,
    lr=2e-5,
    lambda_init=0.05,
    max_len=32,
)

print('PEFT smoke metrics:', {k: v for k, v in metrics.items() if k != 'model_obj'})
