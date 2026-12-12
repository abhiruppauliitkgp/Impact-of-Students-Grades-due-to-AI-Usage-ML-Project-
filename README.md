# Predicting Student Exam Scores

This is my first machine learning project. I wanted to see how well simple models can predict a student's final exam score from their study habits, sleep, attendance, previous GPA, and how many hours they use AI tools.

The whole project is in one notebook: [`StudentTestScore.ipynb`](StudentTestScore.ipynb).

## Dataset

`StudentsAIUsage.csv` has 5,000 students and 8 columns. I used five of them as inputs:

- `Study_Hours_Per_Day`
- `Attendance_Percentage`
- `AI_Tools_Usage_Hours`
- `Sleep_Hours_Per_Night`
- `Previous_GPA`

The value I predict is `Final_Exam_Score`. I don't know whether this data is real or synthetic, so I treat this as a practice exercise and not as a finding about real students.

<!-- Add the link to where you downloaded the dataset here -->

## What I did

1. **Cleaned the data.** 367 rows (7.3%) had a missing value in one of the input columns, so I dropped them. That left 4,633 rows.
2. **Split the data.** I kept 20% as a test set and did not look at it until the end.
3. **Set a baseline.** The simplest "model" always predicts the average score. Any real model has to beat this.
4. **Tried linear regression.**
5. **Tried a decision tree.** A tree with no limit memorises the training data, so I limited its size with `max_leaf_nodes` and tried every value from 2 to 100.
6. **Compared everything fairly.** I used 5-fold cross-validation on the training data to pick the best tree size, then scored each model once on the test set.

The metric is mean absolute error (MAE), which is how many marks the prediction is off by on average. Lower is better.

## Results

| Model | Cross-validated MAE | Test MAE |
|---|---|---|
| Always predict the average | 9.45 | 9.30 |
| Linear regression | 4.24 | **4.10** |
| Decision tree (best size: 75 leaves) | 5.07 | 4.93 |

Linear regression predicts scores to within about 4 marks on average, which is more than twice as accurate as guessing the average.

![Decision tree error versus number of leaves](tree_error_vs_k.png)

The tree gets better as it is allowed more leaves, then flattens out after about 50. Even the best tree stays above the linear regression line.

![Predicted versus actual scores](predicted_vs_actual.png)

## What I learned

- A simple model can beat a more complicated one. The data looks close to a straight-line relationship, which a tree can only approximate with lots of small steps.
- A model's error means nothing without a baseline to compare it with.
- Limiting a tree's size matters. Without a limit it overfits.
- In the linear model, previous GPA (+6.6 marks per point) and study hours (+5.4 marks per hour) had the biggest coefficients. The features are on different scales, so this is not a ranking of importance, and it shows a pattern in the data, not a cause.

## Limitations and next steps

- I dropped rows with missing values. Filling them in (for example with the median) would keep more data.
- I did not use `AI_Usage_Purpose` (for example "Summarization" or "Not Used"). I want to try it next to see whether how students use AI matters, not just how long.
- The linear model sometimes predicts scores above 100, which is impossible. Capping predictions at 100 would fix that.
- I only tried two kinds of model. A random forest is next.

## How to run it

1. Put `StudentTestScore.ipynb` and `StudentsAIUsage.csv` in the same folder.
2. Install the libraries: `pip install -r requirements.txt`
3. Start Jupyter with `jupyter notebook`, open the notebook, and run all cells. The notebook also runs in Google Colab if you upload the CSV.

## Files

- `StudentTestScore.ipynb`: the full analysis, with explanations
- `StudentsAIUsage.csv`: the dataset
- `requirements.txt`: the libraries needed
- `tree_error_vs_k.png`, `predicted_vs_actual.png`: the charts used above
