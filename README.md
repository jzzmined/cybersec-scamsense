# ScamSense: A Text-Based Fake Job Posting Detection System

ScamSense classifies a job posting as **Legitimate** or **Fraudulent** from its text. It was built for CST 9/L – Machine Learning at the University of Mindanao, College of Computing Education (1st Semester, 2nd Term, S.Y. 2026–2027).

**Authors:**
Lyka Jane L. Cabillan || Jasmine Z. Cadeliña

> ScamSense is an advisory tool. It gives a risk score, not a probability, and a "Legitimate" result is not a guarantee of safety.

## Overview

Fake job postings lead to financial loss and identity theft. This project uses the Employment Scam Aegean Dataset (EMSCAD) to compare two approaches:

| Branch | Model | Role |
|---|---|---|
| Baseline | RBF SVM with Binary Bag-of-Words (A1, A2, B1, B2, tuned B2) | Baseline |
| Final model | Stacked model: TF-IDF + logistic regression text score → random forest with structural features | Used in the web app (Stack B) |

The SVM is not a component of the stacked model.

## Dataset

- **Source:** EMSCAD, `fake_job_postings.csv` (University of the Aegean), obtained from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- **Original size:** 17,880 postings (17,014 legitimate, 866 fraudulent)
- **After removing 2,008 exact duplicates:** 15,872 postings (713 fraudulent, 4.49%)
- **Split (stratified, `random_state=42`):** 64% train (10,157), 16% validation (2,540), 20% test (3,175)
- **Input text:** title, company profile, description, requirements, and benefits, joined into one field
- **Labels:** 0 = Legitimate, 1 = Fraudulent

The dataset dates from 2012–2014, so results may not hold for current postings.

## Method

1. Clean the data and remove exact duplicates, then split **before** any augmentation.
2. **SVM baseline:** Binary Bag-of-Words (`CountVectorizer`, unigrams and bigrams) with an RBF SVM. Four configurations (A1, A2, B1, B2) compare C = 1 or 10 and original-only versus original + synthetic fraudulent training data. B2 is then tuned for recall.
3. **Stacked model:**
   - Level 1: TF-IDF (30,000 terms) with logistic regression gives an out-of-fold text score.
   - Level 2: a random forest (500 trees) combines that score with structural features such as empty fields, field lengths, and token counts.
   - Stack B uses only the five text fields. Stack A also uses the dataset's metadata columns.
4. Choose decision thresholds on the **validation set only**, then evaluate once on the untouched test set.
5. Compare models with accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC (average precision), a balanced real-posting test set, and cross-validation.

## Key results (original test set, 143 fraudulent postings)

| Model | Precision | Recall | F1 | TP / FN / FP |
|---|---|---|---|---|
| B2 (RBF SVM, F1 threshold) | 0.915 | 0.755 | 0.828 | 108 / 35 / 10 |
| B2 tuned (0.85 recall target) | 0.797 | 0.797 | 0.797 | 114 / 29 / 29 |
| **Stack B** (0.85 recall target, used in the app) | 0.655 | 0.902 | 0.759 | 129 / 14 / 68 |
| Stack A (0.85 recall target) | 0.795 | 0.867 | 0.829 | 124 / 19 / 32 |

ROC-AUC: 0.966 for B2, 0.988 for Stack B, and 0.991 for Stack A. In five-fold cross-validation, average precision rose from 0.864 (SVM) to 0.896 (text model), 0.909 (Stack B), and 0.925 (Stack A).

Adding synthetic fraudulent postings to the SVM training data did not clearly improve results. The stacked models are trained on real data only.

## Limitations

- One historical dataset (2012–2014), split once, with only 143 fraudulent test postings.
- The structural features reflect how EMSCAD was collected and may be less informative for current postings.
- About 95% of the fraudulent postings in the SVM's balanced training set are synthetic.
- The system does not verify employers, identify scam types, or analyze images, URLs, or sender identity.
- The web app's warning signs and verdict levels were not evaluated.
- Real-world performance has not been tested on independently collected postings.

## Repository contents

| File | Description |
|---|---|
| `ScamSense_LabExam3.ipynb` | Main experiments: A1, A2, B1, B2, and 3-fold cross-validation |
| `ScamSense_final_B2_v4.ipynb` | B2 recall tuning, balanced test, and export |
| `ScamSense_STACK_v4.ipynb` | Stacked models, cross-validation, and export |
| `scamsense_stack.py` | Code defining the stacked model |
| `scamsense_stack_b.joblib`, `scamsense_stack_a.joblib` | Exported stacked models |
| `scamsense_b2_tuned_pipeline.joblib` | Exported tuned B2 |
| `synthetic_fraudulent_postings_9245.csv` | Synthetic fraudulent postings (training only) |

`fake_job_postings.csv` is not included. Download it from Kaggle (link above).

## How to run

1. Open the notebooks in Google Colab.
2. Upload `fake_job_postings.csv` and `synthetic_fraudulent_postings_9245.csv`.
3. Run the notebooks in this order: `ScamSense_LabExam3` → `ScamSense_final_B2_v4` → `ScamSense_STACK_v4`.
4. Use the same scikit-learn version recorded with the exported models when loading them.

## Web application

Built with Streamlit. It loads Stack B and its saved threshold (0.152). You can paste a whole posting or fill in the five fields. The result is an advisory verdict with warning signs and the words that raised the score.

- Live demo: [insert link, if deployed]
- Documentation: [insert link to the paper, if you want to include it]

## Technologies

Python, scikit-learn, pandas, NumPy, matplotlib, joblib, Streamlit, Google Colab.

## References

See the project documentation for the full numbered reference list. The main sources are:
- Vidros et al., "Automatic detection of online recruitment frauds," *Future Internet*, 2017 (EMSCAD).
- Cortes & Vapnik, "Support-vector networks," 1995.
- Wolpert, "Stacked generalization," 1992.
- Breiman, "Random forests," 2001.
