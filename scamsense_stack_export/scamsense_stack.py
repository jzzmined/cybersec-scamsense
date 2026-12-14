"""ScamSense stacked model: TF-IDF + logistic regression text score + structural features -> random forest.

Stage 1: TF-IDF (1-2 word n-grams) + logistic regression gives a text score for every posting.
         For the training rows this score is out-of-fold (5-fold), so stage 2 never sees a score from a model
         that was trained on the same row.
Stage 2: a random forest reads the text score together with structural features
         (empty fields, field lengths, '!' and capital letters, url/email/phone/money tokens, and, for the
         full version, the dataset's own columns such as has_company_logo).
"""
import re, html, json, os
import numpy as np, pandas as pd
import joblib
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

TEXT_COLS = ['title', 'company_profile', 'description', 'requirements', 'benefits']
EXTRA_COLS = ['salary_range', 'employment_type', 'required_experience', 'required_education',
              'industry', 'function', 'department', 'location']
FLAG_COLS = ['has_company_logo', 'has_questions', 'telecommuting']
TOKENS = ['urltoken', 'emailtoken', 'phonetoken', 'moneytoken']


def clean_text(s):
    # identical to build_text() in the notebook (HTML-decode, collapse whitespace, lowercase)
    return re.sub(r'\s+', ' ', html.unescape(str(s))).strip().lower()


def clean_v2(s):
    # placeholders / urls / emails / money become single tokens
    s = re.sub(r'#url_[0-9a-z]+#', ' urltoken ', s)
    s = re.sub(r'#email_[0-9a-z]+#', ' emailtoken ', s)
    s = re.sub(r'#phone_[0-9a-z]+#', ' phonetoken ', s)
    s = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', s)
    s = re.sub(r'\S+@\S+\.\S+', ' emailtoken ', s)
    s = re.sub(r'[$\u20b1\u20ac\u00a3]\s?\d[\d,\.]*', ' moneytoken ', s)
    return re.sub(r'\s+', ' ', s).strip()


def _empty(s):
    return s.isna() | s.fillna('').astype(str).str.strip().eq('')


def _ensure_columns(df):
    df = df.copy().reset_index(drop=True)
    for c in TEXT_COLS + EXTRA_COLS + FLAG_COLS:
        if c not in df.columns:
            df[c] = np.nan
    return df


def _clean_series(df):
    joined = df[TEXT_COLS].fillna('').astype(str).agg(' '.join, axis=1)
    return joined.map(clean_text).map(clean_v2)


def structural_features(df, ctext, full=False):
    f = pd.DataFrame(index=df.index)
    for c in ['company_profile', 'requirements', 'benefits']:
        f[c + '_miss'] = _empty(df[c]).astype(float)
    for c in TEXT_COLS:
        f[c + '_logw'] = np.log1p(df[c].fillna('').astype(str).str.split().str.len())
    raw = df[TEXT_COLS].fillna('').astype(str).agg(' '.join, axis=1)
    f['excl'] = np.log1p(raw.str.count('!'))
    f['caps'] = raw.map(lambda s: sum(ch.isupper() for ch in s) / (len(s) + 1))
    for k in TOKENS:
        f[k] = np.log1p(ctext.str.count(k))
    if full:
        for c in EXTRA_COLS:
            f[c + '_miss'] = _empty(df[c]).astype(float)
        for c in FLAG_COLS:
            f[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(float)
        f['loc_commas'] = df['location'].fillna('').astype(str).str.count(',')
    return f


class StackModel:
    def __init__(self, full_features=False, n_trees=500, min_leaf=1, text_C=10, n_folds=5, seed=42):
        self.full_features, self.n_trees, self.min_leaf = full_features, n_trees, min_leaf
        self.text_C, self.n_folds, self.seed = text_C, n_folds, seed

    def _lr(self):
        return LogisticRegression(C=self.text_C, class_weight='balanced', max_iter=3000, solver='liblinear')

    def fit(self, df, extra_fraud_text=None):
        """df: real postings with a 'fraudulent' column. extra_fraud_text: optional cleaned texts of extra
        (synthetic) fraud postings, used ONLY to train the text model, never the random forest."""
        df = _ensure_columns(df); y = df['fraudulent'].values.astype(int)
        ct = _clean_series(df)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30000, sublinear_tf=True).fit(ct)
        X = self.tfidf.transform(ct)
        Xe = None
        if extra_fraud_text is not None and len(extra_fraud_text) > 0:
            Xe = self.tfidf.transform(pd.Series(extra_fraud_text))
        def train_lr(idx):
            Xa, ya = X[idx], y[idx]
            if Xe is not None:
                Xa = sparse.vstack([Xa, Xe]).tocsr(); ya = np.r_[ya, np.ones(Xe.shape[0], dtype=int)]
            return self._lr().fit(Xa, ya)
        oof = np.zeros(len(df))
        for a, b in StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed).split(X, y):
            oof[b] = train_lr(a).decision_function(X[b])
        self.text_model = train_lr(np.arange(len(df)))
        F = structural_features(df, ct, self.full_features).assign(text_score=oof)
        self.columns_ = list(F.columns)
        self.rf = RandomForestClassifier(self.n_trees, class_weight='balanced_subsample', min_samples_leaf=self.min_leaf,
                                         random_state=self.seed, n_jobs=-1).fit(F.values, y)
        return self

    def _features(self, df):
        df = _ensure_columns(df); ct = _clean_series(df)
        ts = self.text_model.decision_function(self.tfidf.transform(ct))
        return structural_features(df, ct, self.full_features).assign(text_score=ts)[self.columns_]

    def text_score(self, df):
        return self._features(df)['text_score'].values

    def score(self, df):
        """fraud score in [0, 1] (random-forest vote share, not a calibrated probability)"""
        return self.rf.predict_proba(self._features(df).values)[:, 1]

    def importances(self):
        return pd.Series(self.rf.feature_importances_, index=self.columns_).sort_values(ascending=False)


# ---------------------------------------------------------------- website helpers
_cache = {}

def load(model_dir='.', variant='stack_b'):
    key = (model_dir, variant)
    if key not in _cache:
        model = joblib.load(os.path.join(model_dir, f'scamsense_{variant}.joblib'))
        meta = json.load(open(os.path.join(model_dir, f'scamsense_{variant}_meta.json')))
        _cache[key] = (model, meta)
    return _cache[key]


def predict(title='', company_profile='', description='', requirements='', benefits='', model_dir='.',
            variant='stack_b', **extra):
    """extra: optional dataset columns for the full model (has_company_logo, has_questions, telecommuting, ...)"""
    model, meta = load(model_dir, variant)
    row = dict(title=title, company_profile=company_profile, description=description,
               requirements=requirements, benefits=benefits, **extra)
    score = float(model.score(pd.DataFrame([row]))[0]); thr = float(meta['threshold'])
    return {'label': 'fraudulent' if score >= thr else 'legitimate', 'score': round(score, 4),
            'threshold': round(thr, 4), 'model': variant}
