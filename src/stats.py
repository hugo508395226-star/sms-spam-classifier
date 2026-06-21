import os
import re
import json
import numpy as np
import pandas as pd
from collections import Counter
from config import BILINGUAL_CSV, STATIC_DIR

STATS_CACHE = os.path.join(STATIC_DIR, '_stats_cache.json')


def detect_lang(text):
    text = str(text)
    has_cn = bool(re.search(r'[一-鿿]', text))
    has_en = bool(re.search(r'[a-zA-Z]{3,}', text))
    if has_cn and has_en:
        return '中英混合'
    elif has_cn:
        return '中文'
    elif has_en:
        return '英文'
    return '其他'


def generate_stats(force=False):
    if not force and os.path.exists(STATS_CACHE):
        try:
            with open(STATS_CACHE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass

    df = pd.read_csv(BILINGUAL_CSV, encoding='utf-8-sig')

    total = len(df)
    ham_count = int((df['label'] == 0).sum())
    spam_count = int((df['label'] == 1).sum())

    df['text_len'] = df['text'].astype(str).apply(len)
    ham_len = df[df['label'] == 0]['text_len']
    spam_len = df[df['label'] == 1]['text_len']

    df['lang'] = df['text'].apply(detect_lang)

    try:
        import jieba
        from src.preprocessing import load_stopwords, clean_text
        stopwords = load_stopwords()
    except Exception:
        stopwords = set()

    ham_words = Counter()
    spam_words = Counter()
    for _, row in df.iterrows():
        text = str(row['text'])
        try:
            cleaned = clean_text(text)
            tokens = [t.strip().lower() for t in jieba.cut(cleaned)
                     if t.strip() and t.strip().lower() not in stopwords and len(t.strip()) >= 2]
            if row['label'] == 0:
                for t in tokens:
                    ham_words[t] += 1
            else:
                for t in tokens:
                    spam_words[t] += 1
        except Exception:
            pass

    ham_top = ham_words.most_common(15)
    spam_top = spam_words.most_common(15)

    bins = [0, 20, 40, 60, 80, 100, 140, 180, 240, 300, 400, 500]
    bin_labels = [f'{bins[i]}-{bins[i+1]}' for i in range(len(bins)-1)]
    ham_hist = [int(((ham_len >= bins[i]) & (ham_len < bins[i+1])).sum()) for i in range(len(bins)-1)]
    spam_hist = [int(((spam_len >= bins[i]) & (spam_len < bins[i+1])).sum()) for i in range(len(bins)-1)]

    lang_order = ['中文', '英文', '中英混合', '其他']
    ham_by_lang_data = [int(((df['lang'] == l) & (df['label'] == 0)).sum()) for l in lang_order]
    spam_by_lang_data = [int(((df['lang'] == l) & (df['label'] == 1)).sum()) for l in lang_order]

    chart_data = {
        'lang_dist': {k: int(v) for k, v in df['lang'].value_counts().items()},
        'lang_cross': {
            'labels': lang_order,
            'ham': ham_by_lang_data,
            'spam': spam_by_lang_data,
        },
        'length_hist': {
            'labels': bin_labels,
            'ham': ham_hist,
            'spam': spam_hist,
        },
        'ham_words': [{'name': w, 'value': c} for w, c in ham_top[:15][::-1]],
        'spam_words': [{'name': w, 'value': c} for w, c in spam_top[:15][::-1]],
    }

    result = {
        'total': total,
        'ham_count': ham_count,
        'spam_count': spam_count,
        'ham_ratio': ham_count / total,
        'spam_ratio': spam_count / total,
        'ham_mean_len': float(ham_len.mean()),
        'spam_mean_len': float(spam_len.mean()),
        'ham_median_len': float(ham_len.median()),
        'spam_median_len': float(spam_len.median()),
        'lang_dist': {k: int(v) for k, v in df['lang'].value_counts().items()},
        'ham_top_words': [[w, c] for w, c in ham_top[:10]],
        'spam_top_words': [[w, c] for w, c in spam_top[:10]],
        'chart_data': chart_data,
    }

    os.makedirs(os.path.dirname(STATS_CACHE), exist_ok=True)
    with open(STATS_CACHE, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)

    return result
