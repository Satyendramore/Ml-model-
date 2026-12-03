<p align="center">
  <a href="https://colab.research.google.com/drive/18wyambg_leXYgf6P_L6dCwQUB9W5hKiz#scrollTo=43d67250">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab">
  </a>
</p>

# Optimizing Teacher Allocation by Predicting Class Performance Needs

**Run it in Google Colab:** [Open the notebook](https://colab.research.google.com/drive/18wyambg_leXYgf6P_L6dCwQUB9W5hKiz#scrollTo=43d67250)

A machine learning project that uses the **TIMSS 2019 Grade 8** dataset to predict how well a maths class is likely to perform, label classes by how much support they need, and assign the strongest teachers to the classes that need them most.

**Author:** Satyendra More, B.Tech IT, IIIT Sonepat (Roll No. 12412046)

---

## Problem

Teachers are often assigned to classes by timetable convenience, not by need. This project asks: *given a class's teacher and school characteristics, can we predict its maths performance, and can we use that prediction to allocate teachers better?*

## Approach

1. **Build a class-level dataset** from the TIMSS student-teacher link (BST), maths teacher (BTM) and school (BCG) files. The target `math_score` is the class average of the five plausible values `BSMMAT01-05`.
2. **Explore and clean** the data: summary statistics, missing values, correlation heatmap, median imputation, feature scaling.
3. **Train and compare three regression models:** Linear Regression, Random Forest, Gradient Boosting (MAE, RMSE, R², 5-fold cross-validation).
4. **Classify need level** from the predicted score using TIMSS-style cut-offs:
   - below 475: **High** need
   - 475 to 550: **Medium** need
   - above 550: **Low** need
5. **Allocate teachers** with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`), maximising `need weight x teacher strength`, and compare against random allocation.
6. **Save the model** with `joblib` for later predictions.

## Features used

| Feature | TIMSS variable | Meaning |
|---|---|---|
| teacher_experience | BTBG01 | Years of teaching |
| teacher_education | BTBG04 | Education level (1 to 7) |
| teacher_pd_hours_cat | BTBM23 | Maths training hours (1 to 5) |
| teacher_satisfaction | BTBGTJS | Job satisfaction scale |
| homework_freq | BTBM19A | How often maths homework is given (1 to 5) |
| class_size | BTBG10 | Students in the class |
| pct_disadvantaged_cat | BCBG03A | Share of disadvantaged students (1 to 4) |
| instr_minutes | BCBG06B | Instructional minutes |
| school_resources | BCBG13BA-BE | Maths resource shortage, flipped so higher is better |

## Results

Fill these in from your own run:

| Model | MAE | RMSE | R² (test) | R² (5-fold CV) |
|---|---|---|---|---|
| Linear Regression | | | | |
| Random Forest | | | | |
| Gradient Boosting | | | | |

- Best model: 
- Top features: 
- Allocation improvement over random: 

## How to run

**Easiest: Google Colab**

1. Click the **Open In Colab** badge above.
2. Choose **Runtime, then Run all**.
3. The Step 2 cell downloads the TIMSS 2019 Grade 8 SPSS data (about 700 MB) and builds the class table. This can take a few minutes.

If the download fails, the notebook automatically falls back to a built-in TIMSS-style dataset with the same columns, so the full pipeline still runs. You can also set `USE_REAL_TIMSS = False` in Step 2 to use it on purpose, or set `COUNTRY_CODES = ['AUS', 'ENG', 'USA', 'SGP']` to load only a few countries and run faster.

**Locally**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy joblib pyreadstat
jupyter notebook TIMSS_Teacher_Allocation.ipynb
```

## Use the saved model

```python
import joblib, pandas as pd

bundle = joblib.load('teacher_allocation_model.joblib')
model, scaler, cols = bundle['model'], bundle['scaler'], bundle['feature_columns']

new_class = pd.DataFrame([{
    'teacher_experience': 8, 'teacher_education': 5, 'teacher_pd_hours_cat': 3,
    'teacher_satisfaction': 9.5, 'homework_freq': 4, 'class_size': 30,
    'pct_disadvantaged_cat': 2, 'instr_minutes': 300, 'school_resources': 3.0,
}])[cols]

pred = model.predict(scaler.transform(new_class))[0]
print(f'Predicted class maths score: {pred:.1f}')
```

## Repository contents

| File | Description |
|---|---|
| `TIMSS_Teacher_Allocation.ipynb` | Full notebook: data, models, need levels, allocation |
| `teacher_allocation_model.joblib` | Saved best model with its scaler (created by running the notebook) |
| `teacher_allocation.csv` | Allocation output (created by running the notebook) |
| `model_comparison.csv` | Model comparison table (created by running the notebook) |

## Limitations

- TIMSS is observational, so the results show associations, not cause and effect.
- Teacher strength in the allocation step is a simplified score (experience, education, training), and the teacher pool is simulated.
- Several TIMSS variables are categories (for example 1 to 4), not exact numbers.
- Predictions are for a class average, not for individual students.

## Future scope

- Use all plausible values and TIMSS sampling weights.
- Multilevel models for students nested in classes and schools.
- Add constraints such as subject expertise, workload and location.
- Fairness checks and explainability (SHAP).
- A dashboard for school principals.

## Data source

TIMSS 2019 International Database, TIMSS & PIRLS International Study Center, Boston College: https://timss2019.org/international-database/

Please read the TIMSS copyright notice and disclaimer on that site before reusing or redistributing the data. This repository does not include the raw TIMSS files.
