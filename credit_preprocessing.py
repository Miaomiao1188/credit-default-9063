"""Shared preprocessing for UCI credit default. No splitting or training here."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import confusion_matrix
SEED = 42
DATA_URL = 'https://archive.ics.uci.edu/static/public/350/data.csv'
PAY = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
BILLS = [f'BILL_AMT{i}' for i in range(1, 7)]
PAYMENTS = [f'PAY_AMT{i}' for i in range(1, 7)]
RAW_FEATURES = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE'] + PAY + BILLS + PAYMENTS
CAT = ['SEX', 'EDUCATION', 'MARRIAGE'] + PAY
TARGET = 'default'


def load_data(path=None):
    """Use UCI's CSV or an original UCI XLS file; never silently use other data."""
    source = str(path) if path else DATA_URL
    df = pd.read_excel(source, header=1) if source.lower().endswith('.xls') else pd.read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={**{f'X{i}': name for i, name in enumerate(RAW_FEATURES, 1)},
        'Y': TARGET, 'default payment next month': TARGET, 'default.payment.next.month': TARGET})
    expected = ['ID'] + RAW_FEATURES + [TARGET]
    if not set(expected).issubset(df.columns):
        raise ValueError(f'Missing columns: {set(expected) - set(df.columns)}')
    df = df[expected].apply(pd.to_numeric, errors='raise')
    if len(df) != 30000 or df.ID.nunique() != len(df):
        raise ValueError('Expected the original UCI dataset: 30,000 unique client IDs.')
    if df[TARGET].isna().any() or set(df[TARGET].unique()) != {0, 1}:
        raise ValueError('Target must contain only nonmissing 0/1 values.')
    return df


CATEGORICAL_COLS = CAT + [f'payment_ratio_undefined_{i}' for i in range(1, 6)]
NUMERIC_COLS = [c for c in RAW_FEATURES if c not in CAT] + [f'utilization_{i}' for i in range(1, 7)] + [f'payment_ratio_{i}' for i in range(1, 6)] + ['late_months', 'bill_trend']
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
# Clip continuous monetary/ratio/trend features, not IDs, demographics or discrete counts.
CLIP_COLS = ['LIMIT_BAL'] + BILLS + PAYMENTS + [f'utilization_{i}' for i in range(1, 7)] + [f'payment_ratio_{i}' for i in range(1, 6)] + ['bill_trend']


def build_features(df):
    """Fixed row-wise operations; retain ID and optional target; no learned statistics."""
    required = ['ID'] + RAW_FEATURES
    if not set(required).issubset(df.columns):
        raise ValueError(f'Missing columns: {set(required) - set(df.columns)}')
    if df.ID.isna().any() or df.ID.duplicated().any():
        raise ValueError('IDs must be unique and nonmissing')
    X = df[RAW_FEATURES].apply(pd.to_numeric, errors='raise')
    z = X.copy()
    for c in CAT:
        v = X[c].dropna()
        if not np.isfinite(v).all() or not (v == np.floor(v)).all() or (v == -999).any():
            raise ValueError(f'Invalid integer category or reserved sentinel in {c}')
        z[c] = X[c].fillna(-999).astype('int64')
    for i in range(1, 7):
        z[f'utilization_{i}'] = X[f'BILL_AMT{i}'] / X.LIMIT_BAL.where(X.LIMIT_BAL > 0)
    for i in range(1, 6):
        bill = X[f'BILL_AMT{i+1}']
        z[f'payment_ratio_{i}'] = X[f'PAY_AMT{i}'] / bill.where(bill > 0)
        z[f'payment_ratio_undefined_{i}'] = (bill.isna() | (bill <= 0)).astype('int64')
    late = (X[PAY] > 0).astype(float)
    late[X[PAY].isna()] = np.nan
    z['late_months'] = late.sum(axis=1, min_count=len(PAY))
    t = np.arange(6, dtype=float) - 2.5
    z['bill_trend'] = X[BILLS[::-1]].to_numpy() @ t / (t @ t)
    z = z.replace([np.inf, -np.inf], np.nan)
    z.insert(0, 'ID', df.ID)
    if TARGET in df: z[TARGET] = df[TARGET]
    return z


class OutlierClipper(BaseEstimator, TransformerMixin):
    """DataFrame in/out; training-only quantiles, NaNs ignored, never clip categories."""
    def __init__(self, columns=None, lower=0.01, upper=0.99):
        self.columns = columns
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame): raise TypeError('Expected DataFrame')
        if not 0 <= self.lower <= self.upper <= 1: raise ValueError('Invalid quantiles')
        self.columns_ = list(CLIP_COLS if self.columns is None else self.columns)
        if not set(self.columns_).issubset(NUMERIC_COLS): raise ValueError('Only numeric feature columns may be clipped')
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        self.lower_bounds_ = X[self.columns_].quantile(self.lower)
        self.upper_bounds_ = X[self.columns_].quantile(self.upper)
        return self

    def transform(self, X):
        check_is_fitted(self, 'lower_bounds_')
        if not isinstance(X, pd.DataFrame) or list(X.columns) != list(self.feature_names_in_):
            raise ValueError('Expected identical DataFrame columns and order as fit')
        z = X.copy()
        for c in self.columns_:
            lo, hi = self.lower_bounds_[c], self.upper_bounds_[c]
            if pd.notna(lo) and pd.notna(hi): z[c] = z[c].clip(lo, hi)
        return z

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_in_')
        return self.feature_names_in_.copy()


def attach_split(df, path='data/splits/split.csv'):
    s = pd.read_csv(path)
    if set(s.columns) != {'ID','set','fold'} or s.ID.isna().any() or s.ID.duplicated().any():
        raise ValueError('Invalid split columns or IDs')
    if df.ID.isna().any() or df.ID.duplicated().any() or set(df.ID) != set(s.ID):
        raise ValueError('Split must match every original ID exactly once')
    if not s['set'].isin(['train','test']).all(): raise ValueError('Invalid set')
    if not s.loc[s['set']=='train','fold'].isin(range(5)).all() or not s.loc[s['set']=='test','fold'].eq(-1).all():
        raise ValueError('Invalid folds')
    if set(s.loc[s['set']=='train','fold']) != set(range(5)) or not s['set'].eq('test').any():
        raise ValueError('Missing training fold or test set')
    return df.merge(s,on='ID',how='left',validate='one_to_one',sort=False)

def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.96
    d = 1 + z*z/n
    mid = (k/n + z*z/(2*n))/d
    half = z*np.sqrt((k/n)*(1-k/n)/n + z*z/(4*n*n))/d
    return mid-half, mid+half


def _fairness_one(predictions):
    """Reusable by B; labels/predictions must be aligned by ID, never row position."""
    from src.data import age_group

    required = {'ID', 'y_true', 'y_prob', 'y_pred', 'SEX', 'EDUCATION', 'AGE'}
    if not required.issubset(predictions):
        raise ValueError(f'Required columns: {sorted(required)}')
    d = predictions.copy()
    if d.ID.duplicated().any() or d[list(required)].isna().any().any():
        raise ValueError('Duplicate IDs or missing prediction/demographic values.')
    if not d.y_true.isin([0, 1]).all() or not d.y_pred.isin([0, 1]).all():
        raise ValueError('Labels/predictions must be binary.')
    d['age_group'] = age_group(d.AGE)
    d['sex_group'] = d.SEX.map({1: 'male', 2: 'female'}).fillna('unknown')
    # Reporting groups only: retain the original EDUCATION feature for training.
    # Codes 0/4/5/6 are pooled because the separate held-out groups are small.
    d['education_group'] = d.EDUCATION.map({1:'graduate_school', 2:'university',
        3:'high_school'}).fillna('other/unknown')
    rows = []
    for attr in ['sex_group', 'age_group', 'education_group']:
        for group, g in d.groupby(attr, observed=True):
            tn, fp, fn, tp = confusion_matrix(g.y_true, g.y_pred, labels=[0,1]).ravel()
            pos, neg = int(tp+fn), int(tn+fp)
            tpr = tp/pos if pos else np.nan
            fpr = fp/neg if neg else np.nan
            tlo, thi = wilson(tp, pos)
            flo, fhi = wilson(fp, neg)
            rows.append(dict(attribute=attr, group=str(group), n=len(g), positive_n=pos,
                negative_n=neg, default_rate=g.y_true.mean(), TPR=tpr, FPR=fpr,
                TPR_low=tlo, TPR_high=thi, FPR_low=flo, FPR_high=fhi,
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn),
                small_denominator=bool(min(pos,neg)<30)))
    return pd.DataFrame(rows)


def audit_data(df, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df.isna().sum().rename('missing_count').to_csv(out/'missing_counts.csv')
    rows=[]
    for c in CAT:
        for value, count in df[c].value_counts(dropna=False).items():
            rows.append({'column':c,'value':value,'count':int(count)})
    pd.DataFrame(rows).to_csv(out/'category_counts.csv', index=False)
    df.describe().to_csv(out/'numeric_summary.csv')
    return {'rows':len(df), 'features':len(RAW_FEATURES), 'positive_count':int(df[TARGET].sum()),
        'default_rate':float(df[TARGET].mean()), 'missing_cells':int(df.isna().sum().sum()),
        'duplicate_feature_rows':int(df.duplicated(RAW_FEATURES).sum()),
        'negative_bill_cells':int((df[BILLS]<0).sum().sum()),
        'nonpositive_limit_rows':int((df.LIMIT_BAL<=0).sum())}


PREDICTION_COLS = ['ID','model','threshold','y_true','y_prob','y_pred','SEX','EDUCATION','AGE']


def fairness_table(predictions):
    if not set(PREDICTION_COLS).issubset(predictions.columns): raise ValueError('Missing prediction columns')
    d = predictions[PREDICTION_COLS].copy()
    if d.isna().any().any() or d.duplicated(['ID','model','threshold']).any(): raise ValueError('Missing values or duplicate ID/model/threshold')
    if not d.y_prob.between(0,1).all() or not d.threshold.between(0,1).all(): raise ValueError('Invalid probability or threshold')
    if not d.y_pred.eq((d.y_prob >= d.threshold).astype(int)).all(): raise ValueError('Predictions do not match threshold rule >=')
    rows=[]
    for (model, threshold), g in d.groupby(['model','threshold'],sort=False):
        rows.append(_fairness_one(g).assign(model=model,threshold=threshold))
    if not rows: raise ValueError('Empty predictions')
    return pd.concat(rows,ignore_index=True)


def evaluate_predictions(predictions, raw, split_path='data/splits/split.csv', output='results/fairness'):
    """Check held-out IDs and original demographics before group comparisons."""
    test = attach_split(raw,split_path).query("set == 'test'")
    for _, g in predictions.groupby(['model','threshold'],sort=False):
        if set(g.ID)!=set(test.ID): raise ValueError('Each model/threshold must cover all test IDs')
        joined=g.merge(test[['ID',TARGET,'SEX','EDUCATION','AGE']],on='ID',suffixes=('','_raw'),validate='one_to_one')
        for c in ['SEX','EDUCATION','AGE']:
            if not joined[c].eq(joined[c+'_raw']).all(): raise ValueError(f'Original demographic mismatch: {c}')
        if not joined.y_true.eq(joined[TARGET]).all(): raise ValueError('Target mismatch')
    fair=fairness_table(predictions)
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    fair.to_csv(out/'group_metrics.csv',index=False)
    gaps=fair.groupby(['model','threshold','attribute'])[['TPR','FPR']].agg(lambda s:s.max()-s.min() if s.notna().sum()>=2 else np.nan)
    gaps.rename(columns={'TPR':'TPR_gap','FPR':'FPR_gap'}).to_csv(out/'group_gaps.csv')
    import matplotlib.pyplot as plt
    for i, ((model, threshold), g) in enumerate(fair.groupby(['model','threshold'],sort=False)):
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,(attr,h) in zip(axes,g.groupby('attribute')):
            x=np.arange(len(h))
            for metric,offset in [('TPR',-.16),('FPR',.16)]:
                v=h[metric].to_numpy(); ok=np.isfinite(v)
                err=np.vstack([v-h[f'{metric}_low'],h[f'{metric}_high']-v])
                ax.bar(x[ok]+offset,v[ok],.3,yerr=np.maximum(err[:,ok],0),capsize=2,label=metric)
            labels = [f'{group}\n(n={n})' for group, n in zip(h.group, h.n)]
            ax.set(xticks=x,xticklabels=labels,title=attr,ylim=(0,1)); ax.tick_params(axis='x',labelrotation=35); ax.legend()
        fig.suptitle(f'{model} | threshold={threshold} | 95% Wilson intervals')
        fig.tight_layout(); fig.savefig(out/f'fairness_{i:02d}.png',dpi=160); plt.close(fig)
    return fair, gaps
