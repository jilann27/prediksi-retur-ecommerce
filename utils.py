import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PLACEHOLDERS = ['?', '-', 'tidak diisi']

WEIGHT_COL = 'product_weight_kg'
HIKE_COL = 'order_amount_hike_pct'
NUM_OTHER = ['account_age_months', 'promised_delivery_days', 'warehouse_processing_hours',
             'customer_rating', 'delivery_attempts', 'survey_satisfaction_score',
             'support_contact_count', 'locker_distance_km']
CAT_COLS = ['customer_segment', 'order_priority', 'delivery_status', 'package_size',
            'product_category', 'order_value_band', 'payment_method', 'shipping_method',
            'preferred_contact_channel']
FEATURES = [WEIGHT_COL, HIKE_COL] + NUM_OTHER + CAT_COLS   # 19 fitur yang dipakai model


def clean_features(X):
    """Pembersihan berbasis aturan tetap (tidak mempelajari statistik data)."""
    X = X.copy()
    for c in CAT_COLS:                                   # rapikan teks, placeholder -> NaN
        s = X[c].astype('string').str.strip().str.lower()
        s = s.mask(s.isin(PLACEHOLDERS))
        X[c] = s.astype(object).where(s.notna(), np.nan)
    X['order_value_band'] = X['order_value_band'].replace({'oct-49': '10-49'})

    for c in [WEIGHT_COL, HIKE_COL, 'promised_delivery_days', 'customer_rating', 'delivery_attempts',
              'survey_satisfaction_score', 'support_contact_count', 'locker_distance_km']:
        X[c] = pd.to_numeric(X[c], errors='coerce')

    a = X['account_age_months'].astype(str).str.strip().str.lower()   # "<1", ">20", "5 months"
    age = pd.to_numeric(a, errors='coerce')
    age[a == '<1'] = 0
    age[a.str.startswith('>')] = 21
    age = age.fillna(pd.to_numeric(a.str.extract(r'^(\d+)\s*months?$')[0], errors='coerce'))
    X['account_age_months'] = age.astype(float)

    X['customer_rating'] = X['customer_rating'].where(X['customer_rating'].between(1, 5))  # 150/200/999 -> NaN
    w = pd.to_numeric(X['warehouse_processing_hours'], errors='coerce').abs()               # negatif = salah tanda
    w[w > 500] = np.nan                                                                     # > 500 jam tak masuk akal
    X['warehouse_processing_hours'] = w
    return X[FEATURES]


def _nama_fitur(transformer, input_features):
    return np.array(FEATURES)


class QuantileCapper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Memotong ekor atas pada persentil yang dipelajari dari data latih."""
    def __init__(self, upper=0.99):
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.upper_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.upper_)


def buat_preprocessor():
    weight = Pipeline([('imp', SimpleImputer(strategy='median')),
                       ('cap', QuantileCapper(0.99)),
                       ('sc', StandardScaler())])
    hike = Pipeline([('imp', SimpleImputer(strategy='median', add_indicator=True)),   # indikator "nilai asli kosong"
                     ('sc', StandardScaler())])
    num = Pipeline([('imp', SimpleImputer(strategy='median')),
                    ('sc', StandardScaler())])
    cat = Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    ct = ColumnTransformer([('weight', weight, [WEIGHT_COL]),
                            ('hike', hike, [HIKE_COL]),
                            ('num', num, NUM_OTHER),
                            ('cat', cat, CAT_COLS)])
    return Pipeline([('clean', FunctionTransformer(clean_features, feature_names_out=_nama_fitur)),
                     ('prep', ct)])
