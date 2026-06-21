import re
import numpy as np
import pandas as pd
import jieba
from src.preprocessing import tokenize, has_chinese, has_english, clean_text, load_stopwords
from config import MAX_TEXT_LENGTH


def predict_single(text, vectorizer, model):
    result = {
        'prediction': 'unknown',
        'label_cn': '无法判断',
        'confidence': 0.0,
        'top_keywords': [],
        'is_chinese': False,
        'token_count': 0,
        'truncated': False,
        'model_used': '',
        'error': None,
    }

    if not text or not str(text).strip():
        result['error'] = '输入内容为空，请输入短信或邮件文本'
        return result

    text = str(text).strip()
    result['is_chinese'] = has_chinese(text)
    has_en = has_english(text)

    if not result['is_chinese'] and not has_en:
        result['error'] = '无法识别有效的中文或英文内容。请输入包含中文或英文的文本'
        return result

    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]
        result['truncated'] = True

    tokens = tokenize(text)
    result['token_count'] = len(tokens)

    try:
        cleaned = clean_text(text)
        stopwords = load_stopwords()
        raw_tokens = [t.strip().lower() for t in jieba.cut(cleaned) if t.strip()]
        removed = [t for t in raw_tokens if t in stopwords]
        result['preprocess_pipeline'] = {
            'original': text,
            'cleaned': cleaned,
            'raw_token_count': len(raw_tokens),
            'tokens_after': tokens,
            'removed_stopwords': list(dict.fromkeys(removed))[:10],
        }
    except Exception:
        result['preprocess_pipeline'] = None

    if len(tokens) < 2:
        result['error'] = '有效文本内容不足（少于2个有效词），请提供更详细的文本'
        return result

    processed = ' '.join(tokens)
    X = vectorizer.transform([processed])

    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    confidence = float(max(proba))

    result['prediction'] = 'spam' if pred == 1 else 'ham'
    result['label_cn'] = '垃圾信息' if pred == 1 else '正常信息'
    result['confidence'] = confidence

    feature_names = vectorizer.get_feature_names_out()
    nonzero = X.nonzero()[1]
    if result.get('preprocess_pipeline'):
        result['preprocess_pipeline']['vector_nnz'] = len(nonzero)
    if len(nonzero) > 0:
        weights = X.data
        n_top = min(10, len(weights))
        top_indices = nonzero[(-weights).argsort()[:n_top]]
        result['top_keywords'] = [
            {'word': str(feature_names[i]), 'weight': float(X[0, i])}
            for i in top_indices
            if float(X[0, i]) > 0
        ]

    return result


def auto_detect_column(df):
    patterns = [
        r'text', r'content', r'短信内容', r'msg', r'message', r'body',
        r'content', r'内容', r'正文',
    ]
    for pat in patterns:
        for col in df.columns:
            if re.search(pat, str(col), re.IGNORECASE):
                return col
    return df.columns[0]


def predict_batch(filepath, vectorizer, model):
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    col = auto_detect_column(df)
    results = []
    total = len(df)
    for i, (_, row) in enumerate(df.iterrows()):
        text = str(row.get(col, ''))
        r = predict_single(text, vectorizer, model)
        results.append({
            'index': i,
            'text': text[:200],
            'prediction': r['label_cn'],
            'confidence': r['confidence'],
            'error': r['error'],
        })
    return results, col, total
