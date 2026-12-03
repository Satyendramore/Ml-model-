import joblib, pandas as pd

bundle = joblib.load('teacher_allocation_model.joblib')
model, scaler, cols = bundle['model'], bundle['scaler'], bundle['feature_columns']


hints = {
    'teacher_experience':    'years of teaching (0-60)',
    'teacher_education':     'education level 1-7 (5 = Bachelor, 6 = Master, 7 = Doctorate)',
    'teacher_pd_hours_cat':  'maths training hours 1-5 (1 = none, 5 = more than 35 h)',
    'teacher_satisfaction':  'job satisfaction score (about 5-13)',
    'homework_freq':         'maths homework 1-5 (1 = never, 5 = every day)',
    'class_size':            'number of students in the class',
    'pct_disadvantaged_cat': 'disadvantaged students 1-4 (1 = 0-10%, 4 = more than 50%)',
    'instr_minutes':         'instructional minutes (120-800)',
    'school_resources':      'resources 1-4 (1 = big shortage, 4 = no shortage)',
}

def ask(col):
    while True:
        try:
            return float(input(f'{col}  [{hints.get(col, "number")}]: '))
        except ValueError:
            print('  Please type a number.')

print('Enter the details of the class:\n')
values = {c: ask(c) for c in cols}

new_class = pd.DataFrame([values])[cols]
pred = model.predict(scaler.transform(new_class))[0]

if pred < 475:
    level, advice = 'HIGH', 'assign one of your most experienced and best-trained teachers'
elif pred < 550:
    level, advice = 'MEDIUM', 'an average-to-strong teacher is enough'
else:
    level, advice = 'LOW', 'this class is likely to do well; keep it for the remaining teachers'

print(f'\nPredicted maths score : {pred:.1f}')
print(f'Support need level    : {level}')
print(f'Suggestion            : {advice}')