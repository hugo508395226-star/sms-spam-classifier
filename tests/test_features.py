import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.features import build_vectorizer


class TestBuildVectorizer:
    def test_returns_tfidf_vectorizer(self):
        vec = build_vectorizer()
        assert isinstance(vec, TfidfVectorizer)

    def test_max_features_configured(self):
        vec = build_vectorizer()
        assert vec.max_features == 5000

    def test_ngram_range_configured(self):
        vec = build_vectorizer()
        assert vec.ngram_range == (1, 2)


class TestVectorizerFitTransform:
    def test_fit_and_transform(self):
        vec = build_vectorizer()
        # Use repeated words so min_df=2 doesn't prune everything
        texts = [
            "hello world spam spam test",
            "hello world spam winner test",
            "hello world normal message test",
        ]
        X = vec.fit_transform(texts)
        assert X.shape[0] == 3
        assert X.shape[1] <= 5000
        assert X.nnz > 0

    def test_transform_consistent_dimensions(self):
        vec = build_vectorizer()
        train = [
            "normal message content test test",
            "spam spam winner notice test",
        ]
        vec.fit(train)
        test = ["this is a new message"]
        X = vec.transform(test)
        assert X.shape[1] == len(vec.get_feature_names_out())
