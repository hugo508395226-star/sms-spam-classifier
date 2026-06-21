import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock


class TestPredictSingle:
    @pytest.fixture
    def mock_vectorizer(self):
        vec = MagicMock()
        vec.transform.return_value = MagicMock()
        vec.transform.return_value.shape = (1, 100)
        vec.transform.return_value.nonzero.return_value = (
            np.array([0, 0, 0]), np.array([0, 1, 2])
        )
        vec.transform.return_value.data = np.array([0.5, 0.3, 0.2])
        vec.get_feature_names_out.return_value = np.array(['恭喜', '中奖', '链接'])
        return vec

    @pytest.fixture
    def mock_model(self):
        model = MagicMock()
        model.predict.return_value = np.array([1])
        model.predict_proba.return_value = np.array([[0.05, 0.95]])
        return model

    def test_empty_input_returns_error(self, mock_vectorizer, mock_model):
        from src.predict import predict_single
        result = predict_single('', mock_vectorizer, mock_model)
        assert result['error'] is not None

    def test_whitespace_input_returns_error(self, mock_vectorizer, mock_model):
        from src.predict import predict_single
        result = predict_single('   ', mock_vectorizer, mock_model)
        assert result['error'] is not None

    def test_spam_prediction(self, mock_vectorizer, mock_model):
        from src.predict import predict_single
        result = predict_single('恭喜您中奖了', mock_vectorizer, mock_model)
        assert result['prediction'] == 'spam'
        assert result['label_cn'] == '垃圾信息'

    def test_ham_prediction(self, mock_vectorizer, mock_model):
        from src.predict import predict_single
        mock_model.predict.return_value = np.array([0])
        mock_model.predict_proba.return_value = np.array([[0.92, 0.08]])
        result = predict_single('今天中午一起吃饭吗', mock_vectorizer, mock_model)
        assert result['prediction'] == 'ham'
        assert result['label_cn'] == '正常信息'

    def test_confidence_range(self, mock_vectorizer, mock_model):
        from src.predict import predict_single
        result = predict_single('测试文本', mock_vectorizer, mock_model)
        assert 0.0 <= result['confidence'] <= 1.0

    def test_returns_top_keywords(self, mock_vectorizer, mock_model):
        from src.predict import predict_single
        result = predict_single('恭喜中奖点击链接', mock_vectorizer, mock_model)
        assert len(result['top_keywords']) > 0
        for kw in result['top_keywords']:
            assert 'word' in kw
            assert 'weight' in kw
            assert kw['weight'] > 0


class TestAutoDetectColumn:
    def test_detects_text_column(self):
        from src.predict import auto_detect_column
        df = pd.DataFrame({'id': [1, 2], 'text': ['hello', 'world']})
        assert auto_detect_column(df) == 'text'

    def test_detects_chinese_column(self):
        from src.predict import auto_detect_column
        df = pd.DataFrame({'编号': [1, 2], '短信内容': ['你好', '世界']})
        assert auto_detect_column(df) == '短信内容'

    def test_fallback_to_first_column(self):
        from src.predict import auto_detect_column
        df = pd.DataFrame({'col_a': [1, 2], 'col_b': ['a', 'b']})
        assert auto_detect_column(df) == 'col_a'
