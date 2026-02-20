# Advanced Sentiment Analysis System with Fine-Grained Scoring
# This system implements sentiment analysis with 5-level granularity:
# Strong Negative (-2), Light Negative (-1), Neutral (0), Light Positive (+1), Strong Positive (+2)
# Includes negation handling, multiple models, detailed reporting, and BERT-based solution

import pandas as pd
import numpy as np
import re
import nltk
import warnings
import time
import os
from datetime import datetime
from collections import Counter
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix,
    roc_auc_score, balanced_accuracy_score
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback
)
import torch
from torch.utils.data import Dataset
import json
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

warnings.filterwarnings('ignore')

# Download NLTK resources
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)

# Sentiment mapping
SENTIMENT_MAP = {
    -2: "Strong Negative",
    -1: "Light Negative",
    0: "Neutral",
    1: "Light Positive",
    2: "Strong Positive"
}

class SentimentDataset(Dataset):
    """Custom dataset for BERT training"""
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class AdvancedSentimentAnalyzer:
    """Advanced sentiment analysis system with fine-grained scoring"""

    def __init__(self, dataset_path='data/Tweets.csv', output_dir='sentiment_analysis_output'):
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Initialize models
        self.models = {}
        self.vectorizers = {}
        self.training_times = {}
        self.reports = {}

        # Set style for plots
        plt.style.use('default')
        sns.set_palette("husl")

    def load_and_preprocess_data(self):
        """Load data and map to fine-grained sentiment labels"""
        print("Loading dataset...")
        df = pd.read_csv(self.dataset_path)

        print(f"Dataset shape: {df.shape}")
        print(f"Original sentiment distribution:\n{df['airline_sentiment'].value_counts()}")

        # Map to fine-grained sentiment based on confidence
        def map_sentiment(row):
            sentiment = row['airline_sentiment']
            confidence = row['airline_sentiment_confidence']

            if sentiment == 'negative':
                # Use confidence to determine strength
                return -2 if confidence > 0.8 else -1
            elif sentiment == 'positive':
                return 2 if confidence > 0.8 else 1
            else:
                return 0

        df['sentiment_score'] = df.apply(map_sentiment, axis=1)
        df['sentiment_label'] = df['sentiment_score'].map(SENTIMENT_MAP)

        print(f"\nFine-grained sentiment distribution:\n{df['sentiment_score'].value_counts().sort_index()}")

        # Check for class imbalance
        class_counts = df['sentiment_score'].value_counts().sort_index()
        print(f"\nClass imbalance ratios:")
        for score, count in class_counts.items():
            print(f"{SENTIMENT_MAP[score]} ({score}): {count} ({count/len(df)*100:.1f}%)")

        # Split data
        X = df['text']
        y = df['sentiment_score']

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"\nTraining set: {len(self.X_train)} samples")
        print(f"Test set: {len(self.X_test)} samples")

        return df

    def preprocess_text(self, text):
        """Advanced text preprocessing with negation preservation"""
        # Convert to lowercase
        text = text.lower()

        # Remove URLs, mentions, hashtags (keep for sentiment context)
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+', '', text)
        # Keep hashtags as they can indicate sentiment

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Basic spell correction (optional, can be slow)
        # text = str(TextBlob(text).correct())

        # Tokenize
        tokens = nltk.word_tokenize(text)

        # Lemmatization
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(word) for word in tokens]

        # Handle negation: Mark words after negation terms
        processed_tokens = []
        negation_words = {'not', 'no', 'never', 'nor', 'neither', 'none', 'nobody', 'nothing', 'nowhere'}
        negate = False
        negation_distance = 0
        max_negation_distance = 3  # Words to mark after negation

        for word in tokens:
            if word in negation_words:
                negate = True
                negation_distance = 0
                processed_tokens.append(word)  # Keep negation word
            elif negate and negation_distance < max_negation_distance:
                processed_tokens.append(f"NOT_{word}")
                negation_distance += 1
                if negation_distance >= max_negation_distance:
                    negate = False
            else:
                processed_tokens.append(word)
                negate = False
                negation_distance = 0

        # Custom stop words removal (preserve negation and sentiment words)
        stop_words = set(nltk.corpus.stopwords.words('english'))
        preserve_words = negation_words | {'good', 'bad', 'great', 'terrible', 'awesome', 'awful', 'love', 'hate', 'best', 'worst'}
        stop_words = stop_words - preserve_words

        tokens = [word for word in processed_tokens if word not in stop_words]

        return ' '.join(tokens)

    def create_features(self):
        """Create TF-IDF features with preprocessing"""
        print("Creating TF-IDF features...")

        # Preprocess training texts
        self.X_train_processed = [self.preprocess_text(text) for text in self.X_train]
        self.X_test_processed = [self.preprocess_text(text) for text in self.X_test]

        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),  # Include bigrams
            min_df=2,
            max_df=0.95
        )

        self.X_train_tfidf = self.vectorizer.fit_transform(self.X_train_processed)
        self.X_test_tfidf = self.vectorizer.transform(self.X_test_processed)

        print(f"TF-IDF shape: {self.X_train_tfidf.shape}")

        # Handle class imbalance with SMOTE
        print("Applying SMOTE for class balancing...")
        smote = SMOTE(random_state=42, k_neighbors=3)
        self.X_train_balanced, self.y_train_balanced = smote.fit_resample(
            self.X_train_tfidf, self.y_train
        )

        print(f"Balanced training set: {self.X_train_balanced.shape}")

    def train_logistic_regression(self):
        """Train Logistic Regression with hyperparameter tuning"""
        print("Training Logistic Regression...")

        start_time = time.time()

        # Parameter grid
        param_grid = {
            'C': [0.1, 1, 10],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }

        # Use imbalanced pipeline
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000))
        ])

        # Grid search
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=-1
        )

        grid_search.fit(self.X_train_tfidf, self.y_train)

        self.models['Logistic Regression'] = grid_search.best_estimator_
        self.training_times['Logistic Regression'] = time.time() - start_time

        print(f"Best parameters: {grid_search.best_params_}")
        print(".2f")

    def train_svm(self):
        """Train SVM with hyperparameter tuning"""
        print("Training SVM...")

        start_time = time.time()

        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }

        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', SVC(random_state=42, probability=True))
        ])

        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=-1
        )

        grid_search.fit(self.X_train_tfidf, self.y_train)

        self.models['SVM'] = grid_search.best_estimator_
        self.training_times['SVM'] = time.time() - start_time

        print(f"Best parameters: {grid_search.best_params_}")
        print(".2f")

    def train_naive_bayes(self):
        """Train Naive Bayes"""
        print("Training Naive Bayes...")

        start_time = time.time()

        # Multinomial NB works well with TF-IDF
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', MultinomialNB())
        ])

        pipeline.fit(self.X_train_tfidf, self.y_train)

        self.models['Naive Bayes'] = pipeline
        self.training_times['Naive Bayes'] = time.time() - start_time

        print(".2f")

    def train_random_forest(self):
        """Train Random Forest with hyperparameter tuning"""
        print("Training Random Forest...")

        start_time = time.time()

        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }

        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', RandomForestClassifier(random_state=42))
        ])

        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=-1
        )

        grid_search.fit(self.X_train_tfidf, self.y_train)

        self.models['Random Forest'] = grid_search.best_estimator_
        self.training_times['Random Forest'] = time.time() - start_time

        print(f"Best parameters: {grid_search.best_params_}")
        print(".2f")

    def train_bert(self):
        """Train BERT model for sentiment analysis"""
        print("Training BERT...")

        start_time = time.time()

        # Load tokenizer and model
        self.bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        model = BertForSequenceClassification.from_pretrained(
            'bert-base-uncased',
            num_labels=5,  # 5 sentiment classes
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1
        )

        # Adjust labels to 0-4 range for BERT
        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(self.y_train + 2)  # -2,-1,0,1,2 -> 0,1,2,3,4
        y_test_encoded = label_encoder.transform(self.y_test + 2)

        # Create datasets
        train_dataset = SentimentDataset(
            self.X_train.tolist(), y_train_encoded, self.bert_tokenizer
        )
        test_dataset = SentimentDataset(
            self.X_test.tolist(), y_test_encoded, self.bert_tokenizer
        )

        # Training arguments
        training_args = TrainingArguments(
            output_dir='./bert_results',
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./bert_logs',
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            learning_rate=2e-5,
        )

        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )

        trainer.train()

        self.models['BERT'] = trainer
        self.bert_label_encoder = label_encoder
        self.training_times['BERT'] = time.time() - start_time

        print(".2f")

    def evaluate_model(self, model_name):
        """Evaluate a trained model and generate detailed report"""
        print(f"\nEvaluating {model_name}...")

        if model_name == 'BERT':
            return self.evaluate_bert()
        else:
            return self.evaluate_traditional_model(model_name)

    def evaluate_traditional_model(self, model_name):
        """Evaluate traditional ML model"""
        model = self.models[model_name]

        # Predictions
        y_pred = model.predict(self.X_test_tfidf)

        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_test, y_pred, average=None, labels=[-2, -1, 0, 1, 2]
        )
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average='macro'
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            self.y_test, y_pred, average='weighted'
        )

        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred, labels=[-2, -1, 0, 1, 2])

        # Balanced accuracy
        balanced_acc = balanced_accuracy_score(self.y_test, y_pred)

        # ROC AUC (one-vs-rest for multiclass)
        try:
            y_pred_proba = model.predict_proba(self.X_test_tfidf)
            roc_auc = roc_auc_score(self.y_test + 2, y_pred_proba, multi_class='ovr')
        except:
            roc_auc = None

        report = {
            'model_name': model_name,
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'precision_per_class': dict(zip([-2, -1, 0, 1, 2], precision)),
            'recall_per_class': dict(zip([-2, -1, 0, 1, 2], recall)),
            'f1_per_class': dict(zip([-2, -1, 0, 1, 2], f1)),
            'confusion_matrix': cm.tolist(),
            'roc_auc': roc_auc,
            'training_time': self.training_times[model_name],
            'support': dict(zip([-2, -1, 0, 1, 2], support))
        }

        return report

    def evaluate_bert(self):
        """Evaluate BERT model"""
        trainer = self.models['BERT']

        # Get predictions
        predictions = trainer.predict(trainer.eval_dataset)
        y_pred_encoded = np.argmax(predictions.predictions, axis=1)
        y_true_encoded = predictions.label_ids

        # Decode labels back to -2 to 2
        y_pred = self.bert_label_encoder.inverse_transform(y_pred_encoded) - 2
        y_true = self.bert_label_encoder.inverse_transform(y_true_encoded) - 2

        # Calculate metrics (same as traditional)
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=[-2, -1, 0, 1, 2]
        )
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro'
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )

        cm = confusion_matrix(y_true, y_pred, labels=[-2, -1, 0, 1, 2])
        balanced_acc = balanced_accuracy_score(y_true, y_pred)

        # ROC AUC
        try:
            # Get probabilities
            probs = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=1).numpy()
            roc_auc = roc_auc_score(y_true + 2, probs, multi_class='ovr')
        except:
            roc_auc = None

        report = {
            'model_name': 'BERT',
            'accuracy': accuracy,
            'balanced_accuracy': balanced_acc,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'precision_per_class': dict(zip([-2, -1, 0, 1, 2], precision)),
            'recall_per_class': dict(zip([-2, -1, 0, 1, 2], recall)),
            'f1_per_class': dict(zip([-2, -1, 0, 1, 2], f1)),
            'confusion_matrix': cm.tolist(),
            'roc_auc': roc_auc,
            'training_time': self.training_times['BERT'],
            'support': dict(zip([-2, -1, 0, 1, 2], support))
        }

        return report

    def generate_model_report(self, report):
        """Generate detailed report for a single model"""
        model_name = report['model_name']

        # Create PDF report
        filename = f"{self.output_dir}/{model_name.replace(' ', '_')}_report.pdf"
        doc = SimpleDocTemplate(filename, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            spaceAfter=30,
        )
        story.append(Paragraph(f"{model_name} - Detailed Sentiment Analysis Report", title_style))
        story.append(Spacer(1, 12))

        # Model Theory and Architecture
        story.append(Paragraph("1. Model Theory and Architecture", styles['Heading2']))

        if model_name == 'Logistic Regression':
            theory = """
            Logistic Regression is a statistical model that uses a logistic function to model a binary dependent variable. For multiclass problems, it uses one-vs-rest or multinomial approach.
            <br/><br/>
            <b>Architecture:</b> Linear model with sigmoid/softmax activation for classification.
            <br/><br/>
            <b>Why suitable for sentiment analysis:</b> Interpretable, handles sparse text features well, computationally efficient.
            <br/><br/>
            <b>Parameters:</b> Regularization (C={:.3f}), penalty={}, solver={}
            """.format(
                self.models[model_name].named_steps['classifier'].C,
                self.models[model_name].named_steps['classifier'].penalty,
                self.models[model_name].named_steps['classifier'].solver
            )

        elif model_name == 'SVM':
            theory = """
            Support Vector Machines find the optimal hyperplane that maximizes the margin between classes in a high-dimensional space.
            <br/><br/>
            <b>Architecture:</b> Kernel-based classifier with decision boundaries.
            <br/><br/>
            <b>Why suitable:</b> Effective in high-dimensional spaces, handles non-linear relationships via kernels.
            <br/><br/>
            <b>Parameters:</b> C={:.3f}, kernel={}, gamma={}
            """.format(
                self.models[model_name].named_steps['classifier'].C,
                self.models[model_name].named_steps['classifier'].kernel,
                self.models[model_name].named_steps['classifier'].gamma
            )

        elif model_name == 'Naive Bayes':
            theory = """
            Naive Bayes classifiers apply Bayes' theorem with the assumption of conditional independence between features.
            <br/><br/>
            <b>Architecture:</b> Probabilistic classifier based on word frequencies.
            <br/><br/>
            <b>Why suitable:</b> Fast training, works well with text data, handles class imbalance.
            <br/><br/>
            <b>Parameters:</b> Multinomial NB with TF-IDF features.
            """

        elif model_name == 'Random Forest':
            theory = """
            Random Forest is an ensemble method that constructs multiple decision trees and merges their results.
            <br/><br/>
            <b>Architecture:</b> Ensemble of decision trees with bagging and feature randomization.
            <br/><br/>
            <b>Why suitable:</b> Reduces overfitting, handles mixed features, provides feature importance.
            <br/><br/>
            <b>Parameters:</b> n_estimators={}, max_depth={}, min_samples_split={}
            """.format(
                self.models[model_name].named_steps['classifier'].n_estimators,
                self.models[model_name].named_steps['classifier'].max_depth,
                self.models[model_name].named_steps['classifier'].min_samples_split
            )

        elif model_name == 'BERT':
            theory = """
            BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based model pre-trained on large text corpora.
            <br/><br/>
            <b>Architecture:</b> Multi-layer bidirectional transformer encoder with self-attention mechanisms.
            <br/><br/>
            <b>Why suitable:</b> Captures contextual relationships, handles negation and sentiment nuances, state-of-the-art for NLP.
            <br/><br/>
            <b>Parameters:</b> bert-base-uncased, 3 epochs, learning rate=2e-5, batch size=16.
            """

        story.append(Paragraph(theory, styles['Normal']))
        story.append(Spacer(1, 12))

        # Performance Metrics
        story.append(Paragraph("2. Performance Metrics", styles['Heading2']))

        metrics_text = f"""
        <b>Overall Metrics:</b><br/>
        Accuracy: {report['accuracy']:.4f}<br/>
        Balanced Accuracy: {report['balanced_accuracy']:.4f}<br/>
        Macro F1-Score: {report['f1_macro']:.4f}<br/>
        Weighted F1-Score: {report['f1_weighted']:.4f}<br/>
        Training Time: {report['training_time']:.2f} seconds<br/>
        """

        if report['roc_auc']:
            metrics_text += f"ROC AUC: {report['roc_auc']:.4f}<br/>"

        story.append(Paragraph(metrics_text, styles['Normal']))
        story.append(Spacer(1, 12))

        # Per-class metrics
        story.append(Paragraph("3. Per-Class Performance", styles['Heading2']))

        class_data = [['Sentiment', 'Precision', 'Recall', 'F1-Score', 'Support']]
        for score in [-2, -1, 0, 1, 2]:
            class_data.append([
                SENTIMENT_MAP[score],
                f"{report['precision_per_class'][score]:.4f}",
                f"{report['recall_per_class'][score]:.4f}",
                f"{report['f1_per_class'][score]:.4f}",
                report['support'][score]
            ])

        class_table = Table(class_data)
        class_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(class_table)
        story.append(Spacer(1, 12))

        # Confusion Matrix
        story.append(Paragraph("4. Confusion Matrix", styles['Heading2']))

        cm_data = [['Predicted →'] + [SENTIMENT_MAP[s] for s in [-2, -1, 0, 1, 2]]]
        cm_data[0][0] = 'Actual ↓'

        for i, actual in enumerate([-2, -1, 0, 1, 2]):
            row = [SENTIMENT_MAP[actual]]
            for j, predicted in enumerate([-2, -1, 0, 1, 2]):
                row.append(str(report['confusion_matrix'][i][j]))
            cm_data.append(row)

        cm_table = Table(cm_data)
        cm_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('BACKGROUND', (0, 1), (0, -1), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('TEXTCOLOR', (0, 1), (0, -1), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(cm_table)
        story.append(Spacer(1, 12))

        # Strengths and Weaknesses
        story.append(Paragraph("5. Strengths and Weaknesses", styles['Heading2']))

        if model_name == 'Logistic Regression':
            strengths = "Interpretable, fast training/inference, handles sparse features well, probabilistic outputs."
            weaknesses = "Assumes linear relationships, may underperform on complex patterns, sensitive to feature scaling."
        elif model_name == 'SVM':
            strengths = "Effective in high dimensions, handles non-linear relationships via kernels, robust to overfitting."
            weaknesses = "Computationally expensive for large datasets, hard to interpret, requires careful parameter tuning."
        elif model_name == 'Naive Bayes':
            strengths = "Very fast, works well with small datasets, handles class imbalance, interpretable probabilities."
            weaknesses = "Strong independence assumption, may not capture complex relationships, sensitive to feature correlations."
        elif model_name == 'Random Forest':
            strengths = "Handles mixed features, reduces overfitting, provides feature importance, robust to outliers."
            weaknesses = "Can be slow for prediction, may overfit noisy data, less interpretable than single trees."
        elif model_name == 'BERT':
            strengths = "State-of-the-art performance, captures context and negation, handles complex language patterns."
            weaknesses = "Computationally expensive, requires large datasets, hard to interpret, needs significant resources."

        sw_text = f"<b>Strengths:</b> {strengths}<br/><br/><b>Weaknesses:</b> {weaknesses}"
        story.append(Paragraph(sw_text, styles['Normal']))

        # Build PDF
        doc.build(story)
        print(f"Report saved to {filename}")

    def generate_final_comparison_report(self):
        """Generate final comparison report for all models"""
        print("\nGenerating final comparison report...")

        # Collect all reports
        all_reports = []
        for model_name in self.models.keys():
            if model_name in self.reports:
                all_reports.append(self.reports[model_name])

        # Create comparison table
        comparison_data = [['Model', 'Accuracy', 'Macro F1', 'Weighted F1', 'Balanced Acc', 'Training Time (s)']]

        for report in all_reports:
            comparison_data.append([
                report['model_name'],
                f"{report['accuracy']:.4f}",
                f"{report['f1_macro']:.4f}",
                f"{report['f1_weighted']:.4f}",
                f"{report['balanced_accuracy']:.4f}",
                f"{report['training_time']:.2f}"
            ])

        # Find best model
        best_model = max(all_reports, key=lambda x: x['f1_macro'])

        # Create PDF
        filename = f"{self.output_dir}/final_sentiment_analysis_comparison.pdf"
        doc = SimpleDocTemplate(filename, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
        )
        story.append(Paragraph("Advanced Sentiment Analysis - Model Comparison Report", title_style))
        story.append(Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
        story.append(Spacer(1, 12))

        # Overview
        story.append(Paragraph("1. Analysis Overview", styles['Heading2']))
        overview_text = """
        This report compares multiple machine learning models for fine-grained sentiment analysis with 5 sentiment levels:
        Strong Negative (-2), Light Negative (-1), Neutral (0), Light Positive (+1), Strong Positive (+2).
        <br/><br/>
        <b>Key Features:</b>
        <br/>• Negation handling with word marking (e.g., "not good" → "NOT_good")
        <br/>• TF-IDF feature extraction with bigrams
        <br/>• SMOTE for class balancing
        <br/>• Hyperparameter tuning with grid search
        <br/>• BERT-based transformer model for advanced contextual understanding
        """
        story.append(Paragraph(overview_text, styles['Normal']))
        story.append(Spacer(1, 12))

        # Comparison Table
        story.append(Paragraph("2. Model Performance Comparison", styles['Heading2']))

        comp_table = Table(comparison_data)
        comp_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(comp_table)
        story.append(Spacer(1, 12))

        # Best Model Analysis
        story.append(Paragraph("3. Best Performing Model", styles['Heading2']))

        best_text = f"""
        <b>Best Model:</b> {best_model['model_name']}<br/>
        <b>Macro F1-Score:</b> {best_model['f1_macro']:.4f}<br/>
        <b>Accuracy:</b> {best_model['accuracy']:.4f}<br/>
        <b>Balanced Accuracy:</b> {best_model['balanced_accuracy']:.4f}<br/>
        <br/>
        <b>Why this model performs better:</b><br/>
        """

        if best_model['model_name'] == 'BERT':
            best_text += """
            BERT outperforms traditional models because it captures contextual relationships and semantic nuances
            that TF-IDF based models miss. Its bidirectional attention mechanism allows it to understand negation
            and sentiment modifiers more effectively, leading to better performance on complex sentiment expressions.
            """
        elif best_model['model_name'] == 'Random Forest':
            best_text += """
            Random Forest performs well due to its ensemble nature, which reduces overfitting and captures
            complex patterns in the text features. It handles the high-dimensional TF-IDF space effectively
            and provides robust predictions across all sentiment classes.
            """
        elif best_model['model_name'] == 'SVM':
            best_text += """
            SVM excels in high-dimensional spaces and finds optimal decision boundaries for sentiment classification.
            Its kernel trick allows it to model non-linear relationships in text features, leading to superior
            performance on nuanced sentiment distinctions.
            """
        else:
            best_text += """
            This model achieves the best balance of accuracy and computational efficiency for this sentiment
            analysis task, particularly excelling in handling the fine-grained sentiment levels and class imbalance.
            """

        story.append(Paragraph(best_text, styles['Normal']))
        story.append(Spacer(1, 12))

        # Recommendations
        story.append(Paragraph("4. Recommendations", styles['Heading2']))

        rec_text = """
        <b>For Production Use:</b><br/>
        • Use the best-performing model (BERT if resources allow, otherwise Random Forest/SVM)<br/>
        • Implement model monitoring for performance drift<br/>
        • Consider ensemble methods combining multiple models<br/>
        <br/>
        <b>For Further Improvement:</b><br/>
        • Collect more labeled data, especially for minority classes<br/>
        • Experiment with domain-specific pre-training<br/>
        • Implement attention mechanisms for better interpretability<br/>
        • Consider multi-task learning with emotion detection<br/>
        """

        story.append(Paragraph(rec_text, styles['Normal']))

        # Build PDF
        doc.build(story)
        print(f"Final comparison report saved to {filename}")

        # Also save as CSV
        comparison_df = pd.DataFrame(comparison_data[1:], columns=comparison_data[0])
        csv_filename = f"{self.output_dir}/model_comparison_results.csv"
        comparison_df.to_csv(csv_filename, index=False)
        print(f"Comparison CSV saved to {csv_filename}")

    def predict_sentiment(self, text, model_name='BERT'):
        """Predict sentiment for new text"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")

        if model_name == 'BERT':
            # BERT prediction
            inputs = self.bert_tokenizer(
                text, return_tensors='pt', truncation=True,
                padding=True, max_length=128
            )

            with torch.no_grad():
                outputs = self.models[model_name].model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=1)
                predicted_class = torch.argmax(predictions, dim=1).item()

            score = self.bert_label_encoder.inverse_transform([predicted_class])[0] - 2

        else:
            # Traditional ML prediction
            processed_text = self.preprocess_text(text)
            features = self.vectorizer.transform([processed_text])
            score = self.models[model_name].predict(features)[0]

        label = SENTIMENT_MAP[score]
        return f"{label} ({score})"

    def run_complete_analysis(self):
        """Run the complete sentiment analysis pipeline"""
        print("=== Advanced Sentiment Analysis Pipeline ===\n")

        # 1. Load and preprocess data
        self.load_and_preprocess_data()

        # 2. Create features
        self.create_features()

        # 3. Train models
        self.train_logistic_regression()
        self.train_svm()
        self.train_naive_bayes()
        self.train_random_forest()
        self.train_bert()

        # 4. Evaluate all models and generate reports
        for model_name in self.models.keys():
            report = self.evaluate_model(model_name)
            self.reports[model_name] = report
            self.generate_model_report(report)

        # 5. Generate final comparison
        self.generate_final_comparison_report()

        # 6. Save models
        for model_name, model in self.models.items():
            if model_name != 'BERT':
                joblib.dump(model, f"{self.output_dir}/{model_name.replace(' ', '_')}_model.pkl")
            else:
                model.save_model(f"{self.output_dir}/bert_model")

        joblib.dump(self.vectorizer, f"{self.output_dir}/tfidf_vectorizer.pkl")

        print("\n=== Analysis Complete ===")
        print(f"All reports and models saved to: {self.output_dir}")

        # Demo prediction
        print("\nDemo Predictions:")
        test_texts = [
            "This flight was amazing! The service was excellent.",
            "The flight was okay, nothing special.",
            "Terrible experience, flight was delayed and staff was rude.",
            "Not bad, but could be better.",
            "Absolutely horrible, never flying with them again!"
        ]

        for text in test_texts:
            prediction = self.predict_sentiment(text)
            print(f"Text: {text[:50]}...")
            print(f"Prediction: {prediction}\n")

if __name__ == "__main__":
    analyzer = AdvancedSentimentAnalyzer()
    analyzer.run_complete_analysis()