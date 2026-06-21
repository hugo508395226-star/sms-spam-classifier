import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from config import (
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE, TFIDF_MIN_DF,
    MODEL_DIR, BILINGUAL_CSV
)
from src.preprocessing import preprocess_for_tfidf


def build_vectorizer():
    return TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
    )


def load_and_split(test_size=0.2):
    df = pd.read_csv(BILINGUAL_CSV, encoding='utf-8-sig')
    texts = df['text'].tolist()
    labels = df['label'].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )
    return X_train, X_test, y_train, y_test


def fit_vectorizer(X_train):
    processed = preprocess_for_tfidf(X_train)
    vec = build_vectorizer()
    X = vec.fit_transform(processed)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(vec, os.path.join(MODEL_DIR, 'vectorizer.joblib'))
    print(f"向量化完成，特征数: {len(vec.get_feature_names_out())}")
    return vec, X


def transform_texts(vec, texts):
    processed = preprocess_for_tfidf(texts)
    return vec.transform(processed)
