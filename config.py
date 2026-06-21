import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
STOPWORDS_DIR = os.path.join(BASE_DIR, 'stopwords')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
PLOTS_DIR = os.path.join(STATIC_DIR, 'eval_plots')

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
UCI_FILE = "SMSSpamCollection"
BILINGUAL_CSV = os.path.join(DATA_DIR, 'bilingual_dataset.csv')
CHINESE_CSV = os.path.join(DATA_DIR, 'chinese_sms.csv')

CN_HAM_COUNT = 2500
CN_SPAM_COUNT = 2500

TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2

NB_PARAM_GRID = {'alpha': [0.01, 0.1, 0.5, 1.0, 2.0]}
SVC_PARAM_GRID = {'C': [0.01, 0.1, 1.0, 10.0], 'class_weight': [None, 'balanced']}
CV_FOLDS = 5
SCORING = 'f1_macro'

HIT_STOPWORDS_URL = (
    "https://raw.githubusercontent.com/goto456/stopwords/master/"
    "hit_stopwords.txt"
)

CN_FONT_CANDIDATES = [
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simsun.ttc",
]

MAX_TEXT_LENGTH = 500
BATCH_MAX_ROWS = 10000
