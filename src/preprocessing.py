import re
import os
import requests
from config import STOPWORDS_DIR, HIT_STOPWORDS_URL

_stopwords_cache = None

BUILTIN_CN_STOPWORDS = set([
    '的', '了', '在', '是', '我', '你', '他', '她', '它', '们', '这', '那',
    '和', '与', '或', '但', '也', '就', '而', '且', '又', '不', '很', '都',
    '要', '会', '可以', '没有', '如果', '因为', '所以', '虽然', '但是',
    '从', '到', '对', '把', '被', '让', '给', '向', '关于', '对于', '按照',
    '啊', '吧', '吗', '呢', '哦', '嗯', '哈', '呀', '嘛', '呗', '啦',
    '一', '二', '三', '个', '些', '自己', '什么', '怎么', '怎样', '哪',
    '还', '已经', '正在', '将', '着', '过', '得', '地', '的', '有', '为',
    '上', '下', '中', '里', '外', '去', '来', '说', '做', '想', '知道',
    '人', '时候', '现在', '今天', '明天', '昨天', '一点', '一下', '这个',
    '那个', '这样', '那样', '这里', '那里', '以及', '就是', '可以', '可能',
])


def _download_stopwords():
    try:
        resp = requests.get(HIT_STOPWORDS_URL, timeout=10)
        resp.raise_for_status()
        lines = [l.strip() for l in resp.text.splitlines()
                 if l.strip() and not l.startswith('#')]
        if len(lines) < 50:
            return None
        os.makedirs(STOPWORDS_DIR, exist_ok=True)
        path = os.path.join(STOPWORDS_DIR, 'stopwords.txt')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        return set(lines)
    except Exception:
        return None


def load_stopwords():
    global _stopwords_cache
    if _stopwords_cache is not None:
        return _stopwords_cache

    path = os.path.join(STOPWORDS_DIR, 'stopwords.txt')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            cn_set = set(l.strip() for l in f if l.strip())
    else:
        cn_set = _download_stopwords()
        if cn_set is None:
            cn_set = BUILTIN_CN_STOPWORDS

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    merged = cn_set | ENGLISH_STOP_WORDS
    _stopwords_cache = merged
    return merged


def clean_text(text):
    text = str(text).strip()
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^\w\s一-鿿]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    import jieba
    stopwords = load_stopwords()
    cleaned = clean_text(text)
    tokens = jieba.cut(cleaned)
    result = []
    for t in tokens:
        t = t.strip().lower()
        if not t or t in stopwords:
            continue
        if len(t) == 1 and not re.search(r'[一-鿿]', t):
            continue
        result.append(t)
    return result


def has_chinese(text):
    return bool(re.search(r'[一-鿿]', text))


def has_english(text):
    return bool(re.search(r'[a-zA-Z]{3,}', text))


def preprocess_for_tfidf(texts):
    return [' '.join(tokenize(t)) for t in texts]
