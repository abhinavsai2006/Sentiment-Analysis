# Simplified Advanced Sentiment Analysis System
# This system implements sentiment analysis with 5-level granularity
# Focus on traditional ML models with detailed reporting

import pandas as pd
import numpy as np
import re
import nltk
import warnings
import time
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix,
    balanced_accuracy_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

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

class SimplifiedSentimentAnalyzer:
    """Simplified sentiment analysis system with fine-grained scoring"""

    def __init__(self, dataset_path='data/Tweets.csv', output_dir='sentiment_analysis_output'):
        # Get the directory of the script
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isabs(dataset_path):
            dataset_path = os.path.join(script_dir, dataset_path)
        self.dataset_path = dataset_path
        self.output_dir = os.path.join(script_dir, output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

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
                return -2 if confidence > 0.8 else -1
            elif sentiment == 'positive':
                return 2 if confidence > 0.8 else 1
            else:
                return 0

        df['sentiment_score'] = df.apply(map_sentiment, axis=1)
        df['sentiment_label'] = df['sentiment_score'].map(SENTIMENT_MAP)

        print(f"\nFine-grained sentiment distribution:\n{df['sentiment_score'].value_counts().sort_index()}")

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

        # Remove URLs, mentions
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'@\w+', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Tokenize
        tokens = nltk.word_tokenize(text)

        # Lemmatization
        lemmatizer = nltk.WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(word) for word in tokens]

        # Handle negation: Mark words after negation terms
        processed_tokens = []
        negation_words = {'not', 'no', 'never', 'nor', 'neither', 'none', 'nobody', 'nothing', 'nowhere'}
        negate = False
        negation_distance = 0
        max_negation_distance = 3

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
            ngram_range=(1, 2),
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

        param_grid = {
            'C': [0.1, 1],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear']
        }

        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000))
        ])

        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=1  # Reduced jobs for compatibility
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
            'C': [0.1, 1],
            'kernel': ['linear', 'rbf']
        }

        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', SVC(random_state=42, probability=True))
        ])

        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=1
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
            'n_estimators': [50, 100],  # Reduced for speed
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }

        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', RandomForestClassifier(random_state=42))
        ])

        grid_search = GridSearchCV(
            pipeline, param_grid, cv=3, scoring='f1_macro', n_jobs=1
        )

        grid_search.fit(self.X_train_tfidf, self.y_train)

        self.models['Random Forest'] = grid_search.best_estimator_
        self.training_times['Random Forest'] = time.time() - start_time

        print(f"Best parameters: {grid_search.best_params_}")
        print(".2f")

    def evaluate_model(self, model_name):
        """Evaluate a trained model"""
        print(f"\nEvaluating {model_name}...")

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
            'training_time': self.training_times[model_name],
            'support': dict(zip([-2, -1, 0, 1, 2], support))
        }

        return report

    def print_detailed_report(self, report):
        """Print detailed report for a model"""
        print(f"\n{'='*60}")
        print(f"DETAILED REPORT: {report['model_name']}")
        print(f"{'='*60}")

        # Model theory
        print("\n1. MODEL THEORY AND ARCHITECTURE")
        if report['model_name'] == 'Logistic Regression':
            print("Logistic Regression uses a logistic function to model the probability of class membership.")
            print("For multiclass: One-vs-rest approach. Linear model with sigmoid/softmax activation.")
            print("Suitable for sentiment: Interpretable, handles sparse text features, computationally efficient.")
        elif report['model_name'] == 'SVM':
            print("SVM finds optimal hyperplane maximizing margin between classes in high-dimensional space.")
            print("Architecture: Kernel-based classifier with decision boundaries.")
            print("Suitable for sentiment: Effective in high dimensions, handles non-linear relationships.")
        elif report['model_name'] == 'Naive Bayes':
            print("Applies Bayes' theorem with conditional independence assumption between features.")
            print("Architecture: Probabilistic classifier based on word frequencies.")
            print("Suitable for sentiment: Fast, works well with text, handles class imbalance.")
        elif report['model_name'] == 'Random Forest':
            print("Ensemble of decision trees with bagging and feature randomization.")
            print("Architecture: Multiple decision trees voting on predictions.")
            print("Suitable for sentiment: Reduces overfitting, handles mixed features, feature importance.")

        # Performance metrics
        print("\n2. PERFORMANCE METRICS")
        print(f"Accuracy: {report['accuracy']:.4f}")
        print(f"Balanced Accuracy: {report['balanced_accuracy']:.4f}")
        print(f"Macro F1-Score: {report['f1_macro']:.4f}")
        print(f"Weighted F1-Score: {report['f1_weighted']:.4f}")
        print(f"Training Time: {report['training_time']:.2f} seconds")

        # Per-class performance
        print("\n3. PER-CLASS PERFORMANCE")
        print(f"{'Sentiment':<20} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<10}")
        print("-" * 60)
        for score in [-2, -1, 0, 1, 2]:
            print(f"{SENTIMENT_MAP[score]:<20} {report['precision_per_class'][score]:<10.4f} {report['recall_per_class'][score]:<10.4f} {report['f1_per_class'][score]:<10.4f} {report['support'][score]:<10}")

        # Confusion matrix
        print("\n4. CONFUSION MATRIX")
        cm = np.array(report['confusion_matrix'])
        print("Predicted →", [SENTIMENT_MAP[s] for s in [-2, -1, 0, 1, 2]])
        for i, actual in enumerate([-2, -1, 0, 1, 2]):
            print(f"Actual {SENTIMENT_MAP[actual]:<15}", cm[i])

        # Strengths and weaknesses
        print("\n5. STRENGTHS AND WEAKNESSES")
        if report['model_name'] == 'Logistic Regression':
            print("Strengths: Interpretable, fast inference, probabilistic outputs.")
            print("Weaknesses: Assumes linear relationships, sensitive to feature scaling.")
        elif report['model_name'] == 'SVM':
            print("Strengths: Effective in high dimensions, robust to overfitting.")
            print("Weaknesses: Computationally expensive, hard to interpret.")
        elif report['model_name'] == 'Naive Bayes':
            print("Strengths: Very fast, interpretable probabilities, handles imbalance.")
            print("Weaknesses: Strong independence assumption, sensitive to correlated features.")
        elif report['model_name'] == 'Random Forest':
            print("Strengths: Reduces overfitting, handles mixed features, feature importance.")
            print("Weaknesses: Can be slow, less interpretable, may overfit noisy data.")

    def generate_final_comparison(self):
        """Generate final comparison report"""
        print(f"\n{'='*80}")
        print("FINAL MODEL COMPARISON REPORT")
        print(f"{'='*80}")

        # Collect all reports
        all_reports = [self.reports[model] for model in self.models.keys()]

        # Print comparison table
        print(f"{'Model':<20} {'Accuracy':<10} {'Macro F1':<10} {'Weighted F1':<12} {'Balanced Acc':<12} {'Time (s)':<10}")
        print("-" * 85)
        for report in all_reports:
            print(f"{report['model_name']:<20} {report['accuracy']:<10.4f} {report['f1_macro']:<10.4f} {report['f1_weighted']:<12.4f} {report['balanced_accuracy']:<12.4f} {report['training_time']:<10.2f}")

        # Find best model
        best_model = max(all_reports, key=lambda x: x['f1_macro'])
        print(f"\nBEST PERFORMING MODEL: {best_model['model_name']}")
        print(f"Macro F1-Score: {best_model['f1_macro']:.4f}")

        # Save to CSV
        comparison_data = []
        for report in all_reports:
            comparison_data.append({
                'Model': report['model_name'],
                'Accuracy': report['accuracy'],
                'Macro_F1': report['f1_macro'],
                'Weighted_F1': report['f1_weighted'],
                'Balanced_Accuracy': report['balanced_accuracy'],
                'Training_Time': report['training_time']
            })

        df = pd.DataFrame(comparison_data)
        df.to_csv(f"{self.output_dir}/model_comparison_results.csv", index=False)
        print(f"\nComparison results saved to: {self.output_dir}/model_comparison_results.csv")

    def predict_sentiment(self, text, model_name='Random Forest'):
        """Predict sentiment for new text"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained")

        processed_text = self.preprocess_text(text)
        features = self.vectorizer.transform([processed_text])
        score = self.models[model_name].predict(features)[0]

        label = SENTIMENT_MAP[score]
        return f"{label} ({score})"

    def run_analysis(self):
        """Run the complete analysis pipeline"""
        print("=== ADVANCED SENTIMENT ANALYSIS PIPELINE ===\n")

        # 1. Load and preprocess data
        self.load_and_preprocess_data()

        # 2. Create features
        self.create_features()

        # 3. Train models
        self.train_logistic_regression()
        self.train_svm()
        self.train_naive_bayes()
        self.train_random_forest()

        # 4. Evaluate all models
        for model_name in self.models.keys():
            report = self.evaluate_model(model_name)
            self.reports[model_name] = report
            self.print_detailed_report(report)

        # 5. Generate final comparison
        self.generate_final_comparison()

        # 6. Save models
        for model_name, model in self.models.items():
            joblib.dump(model, f"{self.output_dir}/{model_name.replace(' ', '_')}_model.pkl")

        joblib.dump(self.vectorizer, f"{self.output_dir}/tfidf_vectorizer.pkl")

        print("\n=== ANALYSIS COMPLETE ===")
        print(f"All models and vectorizer saved to: {self.output_dir}")

        # Demo prediction
        print("\nDEMO PREDICTIONS:")
        test_texts = [
            "This flight was amazing! The service was excellent.",
            "The flight was okay, nothing special.",
            "Terrible experience, flight was delayed and staff was rude.",
            "Not bad, but could be better.",
            "Absolutely horrible, never flying with them again!"
        ]

        for text in test_texts:
            prediction = self.predict_sentiment(text)
            print(f"Text: {text}")
            print(f"Prediction: {prediction}\n")

if __name__ == "__main__":
    analyzer = SimplifiedSentimentAnalyzer()
    analyzer.run_analysis()