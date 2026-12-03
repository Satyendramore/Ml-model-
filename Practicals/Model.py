import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import linear_sum_assignment
import warnings; warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
print('Libraries ready')

import os, sys, subprocess, zipfile

USE_REAL_TIMSS = True
COUNTRY_CODES = None
ZIP_URL = 'https://timss2019.org/international-database/downloads/T19_G8_SPSS%20Data.zip'

def find_files(prefix):
    out = []
    for root, _, fs in os.walk('timss'):
        for f in fs:
            fl = f.lower()
            if fl.startswith(prefix) and fl.endswith('m7.sav') and len(fl) == 12:
                out.append(os.path.join(root, f))
    return sorted(out)

def load_type(prefix, wanted):
    import pyreadstat
    frames = []
    for p in find_files(prefix):
        code = os.path.basename(p)[3:6].upper()
        if COUNTRY_CODES and code not in COUNTRY_CODES:
            continue
        _, meta = pyreadstat.read_sav(p, metadataonly=True)
        cols = [c for c in wanted if c in meta.column_names]
        d, _ = pyreadstat.read_sav(p, usecols=cols)
        frames.append(d)
    if not frames:
        raise FileNotFoundError('No ' + prefix.upper() + ' files found')
    return pd.concat(frames, ignore_index=True)

def valid(s, lo, hi):
    return s.where((s >= lo) & (s <= hi))

def build_real_timss():
    if not os.path.isdir('timss'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyreadstat'], check=True)
        print('Downloading TIMSS data (about 700 MB), please wait...')
        subprocess.run(['wget', '-q', ZIP_URL, '-O', 'spss.zip'], check=True)
        zipfile.ZipFile('spss.zip').extractall('timss')
        for root, _, fs in os.walk('timss'):
            for f in fs:
                if f.lower().endswith('.zip'):
                    zipfile.ZipFile(os.path.join(root, f)).extractall('timss')
    pv = ['BSMMAT01', 'BSMMAT02', 'BSMMAT03', 'BSMMAT04', 'BSMMAT05']
    bst = load_type('bst', ['IDCNTRY', 'IDSCHOOL', 'IDCLASS', 'IDSTUD', 'IDTEALIN'] + pv)
    bst['math_score'] = bst[pv].mean(axis=1)
    cls = bst.groupby(['IDCNTRY', 'IDSCHOOL', 'IDCLASS', 'IDTEALIN'], as_index=False).agg(
        math_score=('math_score', 'mean'), n_students=('IDSTUD', 'count'))
    cls = cls[cls.n_students >= 5]

    btm_cols = ['IDCNTRY', 'IDSCHOOL', 'IDTEALIN', 'BTBG01', 'BTBG04', 'BTBG10',
                'BTBM19A', 'BTBM23', 'BTBGTJS']
    btm = load_type('btm', btm_cols).drop_duplicates(['IDCNTRY', 'IDSCHOOL', 'IDTEALIN'])
    bcg_cols = ['IDCNTRY', 'IDSCHOOL', 'BCBG03A', 'BCBG06B'] + ['BCBG13B' + c for c in 'ABCDE']
    bcg = load_type('bcg', bcg_cols).drop_duplicates(['IDCNTRY', 'IDSCHOOL'])

    m = cls.merge(btm, on=['IDCNTRY', 'IDSCHOOL', 'IDTEALIN'], how='inner')
    m = m.merge(bcg, on=['IDCNTRY', 'IDSCHOOL'], how='left')

    out = pd.DataFrame({
        'teacher_experience': valid(m['BTBG01'], 0, 60),
        'teacher_education': valid(m['BTBG04'], 1, 7),
        'teacher_pd_hours_cat': valid(m['BTBM23'], 1, 5),
        'teacher_satisfaction': m['BTBGTJS'],
        'homework_freq': valid(m['BTBM19A'], 1, 5),
        'class_size': valid(m['BTBG10'], 1, 120),
        'pct_disadvantaged_cat': valid(m['BCBG03A'], 1, 4),
        'instr_minutes': valid(m['BCBG06B'], 120, 800),
        'school_resources': 5 - pd.concat(
            [valid(m['BCBG13B' + c], 1, 4) for c in 'ABCDE'], axis=1).mean(axis=1),
        'math_score': m['math_score'],
    })
    out = out.dropna(axis=1, how='all')
    return out[out.math_score.notna()].reset_index(drop=True)

df = None
if USE_REAL_TIMSS:
    try:
        df = build_real_timss()
        USE_REAL = True
    except Exception as e:
        print('Could not load real TIMSS data:', e)
        print('Using the built-in TIMSS-style data instead.')

if df is None:
    USE_REAL = False
    rng = np.random.default_rng(42)
    n = 1500
    df = pd.DataFrame({
        'teacher_experience': rng.integers(0, 35, n),
        'teacher_education': rng.integers(1, 5, n),
        'teacher_pd_hours_cat': rng.integers(1, 6, n),
        'class_size': rng.integers(15, 46, n),
        'school_resources': rng.integers(1, 5, n),
        'pct_disadvantaged_cat': rng.integers(1, 5, n),
        'instr_minutes': rng.integers(180, 420, n),
        'teacher_satisfaction': rng.uniform(5, 13, n).round(2),
        'homework_freq': rng.integers(1, 6, n),
    })
    df['math_score'] = (
        470 + 1.6*df.teacher_experience.clip(upper=20) + 9*df.teacher_education
        + 6*df.teacher_pd_hours_cat - 1.1*df.class_size + 12*df.school_resources
        - 14*df.pct_disadvantaged_cat + 0.1*df.instr_minutes + 4*df.teacher_satisfaction
        + 4*df.homework_freq + rng.normal(0, 22, n)).round(1)
    for c in ['teacher_pd_hours_cat', 'teacher_satisfaction', 'school_resources']:
        df.loc[rng.choice(n, 60, replace=False), c] = np.nan

print('Using REAL TIMSS data' if USE_REAL else 'Using TIMSS-style data')
print(df.shape)
df.head()

print(df.info())
print('\nMissing values:\n', df.isnull().sum())
df.describe().T

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df['math_score'], kde=True, ax=ax[0], color='steelblue')
ax[0].set_title('Distribution of class math score')
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt='.2f', cmap='coolwarm', ax=ax[1], annot_kws={'size':7})
ax[1].set_title('Correlation heatmap')
plt.tight_layout(); plt.show()

df = df.fillna(df.median(numeric_only=True))
X = df.drop(columns=['math_score'])
y = df['math_score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)
print('Train:', X_train.shape, ' Test:', X_test.shape)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=200, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
}
rows, preds = [], {}
for name, m in models.items():
    m.fit(X_train_s, y_train)
    p = m.predict(X_test_s); preds[name] = p
    cv = cross_val_score(m, X_train_s, y_train, cv=5, scoring='r2').mean()
    rows.append([name, mean_absolute_error(y_test, p),
                 np.sqrt(mean_squared_error(y_test, p)), r2_score(y_test, p), cv])
results = pd.DataFrame(rows, columns=['Model','MAE','RMSE','R2 (test)','R2 (5-fold CV)']).round(3)
results

best_name = results.sort_values('R2 (test)', ascending=False).iloc[0]['Model']
best = models[best_name]; best_pred = preds[best_name]
print('Best model:', best_name)
plt.figure(figsize=(5,5))
plt.scatter(y_test, best_pred, alpha=0.4)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('Actual score'); plt.ylabel('Predicted score'); plt.title('Actual vs Predicted - '+best_name)
plt.show()

if hasattr(best, 'feature_importances_'):
    imp = pd.Series(best.feature_importances_, index=X.columns)
else:
    imp = pd.Series(np.abs(best.coef_), index=X.columns)
imp.sort_values().plot(kind='barh', figsize=(7,4), color='teal')
plt.title('Feature importance'); plt.show()

test_df = X_test.copy()
test_df['actual_score'] = y_test.values
test_df['predicted_score'] = best_pred
def need(s): return 'High' if s < 475 else ('Medium' if s < 550 else 'Low')
test_df['need_level'] = test_df['predicted_score'].apply(need)
print(test_df['need_level'].value_counts())
test_df['need_level'].value_counts().plot(kind='bar', color=['crimson','orange','green'])
plt.title('Classes by predicted need'); plt.show()


rng = np.random.default_rng(7)
classes = test_df.sample(30, random_state=1).reset_index(drop=True)
teachers = pd.DataFrame({
    'teacher_id': [f'T{i+1:02d}' for i in range(30)],
    'experience': rng.integers(0, 30, 30),
    'education': rng.integers(1, 5, 30),
    'pd_hours': rng.integers(0, 80, 30)})
teachers['strength'] = (0.5*teachers.experience/30 + 0.3*teachers.education/4 + 0.2*teachers.pd_hours/80).round(3)

classes['need_weight'] = ((600 - classes.predicted_score) / (600 - classes.predicted_score.min())).clip(0, 1)

gain = np.outer(classes.need_weight, teachers.strength)
r, c = linear_sum_assignment(-gain)

alloc = pd.DataFrame({'class_no': r+1,
                      'predicted_score': classes.predicted_score.values[r].round(1),
                      'need_level': classes.need_level.values[r],
                      'teacher': teachers.teacher_id.values[c],
                      'teacher_strength': teachers.strength.values[c]})
optimized_gain = gain[r, c].sum()

rand_gain = np.mean([gain[np.arange(30), rng.permutation(30)].sum() for _ in range(1000)])
print(f'Optimized total benefit : {optimized_gain:.2f}')
print(f'Random allocation (avg) : {rand_gain:.2f}')
print(f'Improvement             : {100*(optimized_gain-rand_gain)/rand_gain:.1f}%')
alloc.sort_values('predicted_score').head(10)

alloc.to_csv('teacher_allocation.csv', index=False)
results.to_csv('model_comparison.csv', index=False)
print('Saved teacher_allocation.csv and model_comparison.csv')



