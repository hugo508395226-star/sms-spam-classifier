import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.preprocessing import clean_text, tokenize, has_chinese, has_english, preprocess_for_tfidf


class TestCleanText:
    def test_removes_url(self):
        text = "点击 http://spam.com/path 领取奖品"
        result = clean_text(text)
        assert 'http' not in result
        assert '领取奖品' in result

    def test_removes_email(self):
        text = "联系 admin@spam.com 获取信息"
        result = clean_text(text)
        assert 'admin@spam.com' not in result or '@' not in result

    def test_removes_punctuation(self):
        text = "你好！这是测试对吧？"
        result = clean_text(text)
        assert '！' not in result
        assert '？' not in result

    def test_normalizes_whitespace(self):
        text = "你好    世界\n\n测试"
        result = clean_text(text)
        assert '    ' not in result
        assert '\n' not in result

    def test_handles_empty_string(self):
        assert clean_text('') == ''
        assert clean_text('   ') == ''

    def test_preserves_chinese_characters(self):
        text = "这是一条正常短信"
        result = clean_text(text)
        assert '这是' in result


class TestTokenize:
    def test_tokenize_chinese(self):
        tokens = tokenize("今天天气真好")
        assert len(tokens) >= 2

    def test_tokenize_english(self):
        tokens = tokenize("Hello world this is a test")
        assert len(tokens) >= 3
        assert 'hello' in tokens
        assert 'world' in tokens

    def test_tokenize_filters_single_char_non_chinese(self):
        tokens = tokenize("a b c 你好")
        assert 'a' not in tokens
        assert 'b' not in tokens


class TestLanguageDetection:
    def test_has_chinese_true(self):
        assert has_chinese("这是一条中文短信")

    def test_has_chinese_false(self):
        assert not has_chinese("This is English only")

    def test_has_english_true(self):
        assert has_english("This is an English sentence")

    def test_has_english_short_false(self):
        assert not has_english("a b")


class TestPreprocessForTfidf:
    def test_returns_joined_strings(self):
        texts = ["今天天气真好", "这是一条测试"]
        result = preprocess_for_tfidf(texts)
        assert len(result) == 2
        assert isinstance(result[0], str)
        assert ' ' in result[0]
