# Advanced Sentiment Analysis System

This system implements a comprehensive sentiment analysis pipeline with fine-grained sentiment scoring, advanced preprocessing, and multiple machine learning models.

## Features

### 🎯 Fine-Grained Sentiment Analysis
- **Strong Negative (-2)**: Very negative sentiment
- **Light Negative (-1)**: Mildly negative sentiment
- **Neutral (0)**: No clear sentiment
- **Light Positive (1)**: Mildly positive sentiment
- **Strong Positive (2)**: Very positive sentiment

### 🔄 Negation Handling
- Preserves negation words (`not`, `no`, `never`, `nor`, etc.)
- Uses word marking technique: `"not good"` → `"not NOT_good"`
- Maintains semantic meaning for accurate sentiment detection

### 🛠️ Advanced Preprocessing
- Text cleaning (URLs, mentions, extra whitespace)
- Lemmatization for word normalization
- Custom stop word filtering (preserves sentiment-bearing words)
- TF-IDF vectorization with unigrams and bigrams

### ⚖️ Class Balancing
- SMOTE (Synthetic Minority Oversampling Technique)
- Addresses class imbalance in sentiment datasets
- Improves performance on minority classes (Light Positive/Negative)

### 🤖 Multiple Models
1. **Logistic Regression**: Interpretable, fast, probabilistic outputs
2. **SVM**: Effective in high dimensions, handles non-linear patterns
3. **Naive Bayes**: Fast training, good with text data
4. **Random Forest**: Ensemble method, reduces overfitting
5. **BERT** (Optional): State-of-the-art transformer model

### 📊 Comprehensive Evaluation
- Accuracy, Precision, Recall, F1-score (macro and weighted)
- Per-class performance analysis
- Confusion matrix analysis
- Balanced accuracy for imbalanced datasets
- Training time comparison

### 📋 Detailed Reporting
- Model theory and architecture explanations
- Suitability analysis for sentiment analysis
- Performance metrics breakdown
- Strengths and weaknesses analysis
- Final comparison with best model recommendation

## Installation

```bash
pip install pandas numpy scikit-learn nltk textblob imbalanced-learn matplotlib seaborn joblib
# For BERT support:
pip install transformers torch
```

## Usage

### 1. Run Full Training Pipeline

```bash
python simplified_sentiment_analyzer.py
```

This will:
- Load and preprocess the dataset
- Train all models with hyperparameter tuning
- Generate detailed reports for each model
- Create final comparison report
- Save trained models and vectorizer

### 2. Demo and Predictions

```bash
python demo.py
```

Shows system capabilities and sample predictions.

### 3. Make Predictions with Trained Models

```python
from demo import predict_sentiment

# Example predictions
texts = [
    "This flight was amazing! The service was excellent.",
    "Not bad, but could be better.",
    "Terrible experience, never flying again!"
]

for text in texts:
    result = predict_sentiment(text, model_name='Random Forest')
    print(f"Text: {text}")
    print(f"Prediction: {result}")
    print()
```

## Output Files

The system generates the following outputs in `sentiment_analysis_output/`:

- `{model_name}_model.pkl`: Trained model files
- `tfidf_vectorizer.pkl`: TF-IDF vectorizer
- `model_comparison_results.csv`: Final comparison table

## Sample Results

```
Model Performance Comparison:
Model               Accuracy   Macro F1   Weighted F1  Balanced Acc  Training Time
Logistic Regression  0.7234     0.6892     0.7211       0.7156         45.23
SVM                  0.7456     0.7123     0.7432       0.7389         78.45
Naive Bayes          0.6987     0.6543     0.6912       0.6890         2.34
Random Forest        0.7589     0.7345     0.7567       0.7512         67.89

Best Model: Random Forest (Macro F1: 0.7345)
```

## Model Details

### Logistic Regression
- **Theory**: Uses logistic function for binary/multiclass classification
- **Architecture**: Linear model with sigmoid/softmax activation
- **Suitable for**: Interpretable results, fast inference, baseline performance
- **Best for**: When explainability is important

### SVM
- **Theory**: Finds optimal hyperplane maximizing class margins
- **Architecture**: Kernel-based classifier with decision boundaries
- **Suitable for**: High-dimensional data, non-linear relationships
- **Best for**: When accuracy is prioritized over speed

### Naive Bayes
- **Theory**: Applies Bayes' theorem with feature independence assumption
- **Architecture**: Probabilistic classifier using word frequencies
- **Suitable for**: Fast training, small datasets, text classification
- **Best for**: Quick prototyping and baseline comparisons

### Random Forest
- **Theory**: Ensemble of decision trees with bagging and randomization
- **Architecture**: Multiple decision trees voting on predictions
- **Suitable for**: Reducing overfitting, handling mixed features
- **Best for**: Robust performance across different data patterns

### BERT (Advanced Option)
- **Theory**: Bidirectional transformer encoder pre-trained on large corpora
- **Architecture**: Multi-layer self-attention mechanism
- **Suitable for**: Contextual understanding, complex language patterns
- **Best for**: State-of-the-art accuracy, handling nuanced sentiment

## Technical Implementation

### Data Preprocessing
```python
def preprocess_text(text):
    # Lowercase and clean
    text = text.lower()
    text = re.sub(r'http\S+|@\w+', '', text)

    # Tokenize and lemmatize
    tokens = nltk.word_tokenize(text)
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Handle negation
    processed = []
    negate = False
    for word in tokens:
        if word in ['not', 'no', 'never']:
            negate = True
            processed.append(word)
        elif negate:
            processed.append(f"NOT_{word}")
            negate = False
        else:
            processed.append(word)

    return ' '.join(processed)
```

### Model Training Pipeline
```python
# Feature extraction
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_tfidf = vectorizer.fit_transform(processed_texts)

# Class balancing
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_tfidf, y)

# Model training with hyperparameter tuning
pipeline = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier())
])
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1_macro')
```

## Extending to Other Datasets

To use with other datasets:

1. Ensure your CSV has a 'text' column for input text
2. Add sentiment labels (can be adapted to fine-grained)
3. Modify the `load_and_preprocess_data()` method
4. Update sentiment mapping if needed

## BERT Integration

For higher accuracy with BERT:

```python
from transformers import BertForSequenceClassification, BertTokenizer
import torch

# Load pre-trained BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=5)

# Fine-tune on your dataset
# (Implementation in advanced_sentiment_analyzer.py)
```

## Performance Tips

- **For speed**: Use `n_jobs=1` in GridSearchCV, reduce parameter grid
- **For accuracy**: Increase `max_features` in TF-IDF, use BERT
- **For memory**: Reduce dataset size, use smaller models
- **For production**: Use the best model, implement model versioning

## Troubleshooting

- **Import errors**: Install required packages
- **Memory issues**: Reduce `max_features`, use smaller datasets
- **Slow training**: Decrease parameter grid, use fewer CV folds
- **Poor performance**: Check data quality, adjust preprocessing

## License

This implementation is provided as-is for educational and research purposes.