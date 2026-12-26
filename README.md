# Travel insurance purchase prediction

Can we predict which customers will buy a travel insurance package? This Python course project uses eight customer attributes to estimate purchase likelihood. A decision tree correctly classified **333 of 398** unseen records. It was precise when it predicted a purchase, but missed **53 of 142 buyers**.

## Run locally

Use Python 3.13 and open PowerShell in the project folder. The training data and three example customers are included. Internet access is needed only to install dependencies.

1. Create an isolated environment and install the libraries.

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Train the models and regenerate the charts and metrics in `reports/`.

   ```powershell
   .\.venv\Scripts\python.exe train.py
   ```

3. Predict purchases for the three rows in [customers.csv](data/customers.csv).

   ```powershell
   .\.venv\Scripts\python.exe predict.py
   ```

4. To score your own customers, copy the example CSV, keep its header and replace its rows. Pass the new file path as an argument.

   ```powershell
   .\.venv\Scripts\python.exe predict.py "data/my_customers.csv"
   ```

On macOS or Linux use `python3.13 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`. Run training once before prediction and again after changing the training data. Only use a locally generated `insurance.joblib` file. Loading an untrusted joblib file can execute code.

## Project report

### Data and cleaning

The bundled [training CSV](data/TravelInsurancePrediction.csv) comes from [Travel Insurance Prediction Data on Kaggle](https://www.kaggle.com/datasets/tejashvi14/travel-insurance-prediction-data) (CC0). It records a travel company's 2019 offer. Of 1,987 records, 710 customers bought insurance (35.7%) and 1,277 did not. The target `TravelInsurance` equals 1 for purchase and 0 otherwise.

| Input | Meaning and format |
|---|---|
| Age | Whole years, 25–35 in this sample |
| Employment Type | Government Sector or Private Sector/Self Employed |
| GraduateOrNot | College graduate, Yes or No |
| AnnualIncome | Annual income in INR, rounded to the nearest 50,000 in the source |
| FamilyMembers | Family size, 2–9 in the sample |
| ChronicDiseases | 1 for present, 0 for absent |
| FrequentFlyer | At least four flight booking occasions over two years, Yes or No |
| EverTravelledAbroad | Previous international travel, Yes or No |

[common.py](common.py) selects these eight inputs, excluding the exported row number. It checks required columns, positive numeric values and allowed categories. Training requires complete binary labels.

* **Missing values.** The source has none. For future blanks, each training fold supplies medians for numeric fields and the most common value for categorical fields. The saved pipeline applies those same values at prediction time.
* **Outliers.** I checked the observed ranges. Annual income spans INR 300,000–1,800,000. The middle half lies between INR 600,000 and 1,250,000. Even the highest income falls below the standard upper outlier fence of 2,225,000 (upper quartile plus 1.5 times the interquartile range). I kept the full range. Age and family size also have plausible limits.
* **Repeated profiles.** The eight inputs describe 1,102 distinct profiles, of which 147 have both purchase outcomes. Rounded incomes and broad categories can make different customers look identical. Without customer identifiers, deleting repeated rows could distort purchase rates. All rows are retained and matching profiles stay together in every split.

### What the training data shows

![Purchase rates grouped by income, flight bookings and international travel](reports/purchase_rates.png)

* Purchases rose from 18.9% among 444 people earning up to INR 600,000 to 89.6% among 135 earning above INR 1,400,000.
* Of 292 customers with international travel history, 79.5% purchased, compared with 25.9% of the other 1,297.
* Frequent flyers purchased at 56.9%, compared with 30.4% for other customers.

These are associations. The data cannot establish why someone purchased insurance.

### Training and model choice

[train.py](train.py) reserves one of five grouped folds for final evaluation (398 rows). It uses the other 1,589 rows for exploration and four-fold cross-validation. Each round trains on three folds and scores the fourth. Splits aim to preserve the buyer proportion and use seed 42. Preprocessing is fitted separately within each round.

Numeric fields are standardized to put values such as age and income on comparable scales for logistic regression. One-hot encoding turns each category into an indicator. Two additional features were evaluated together. Income divided by family size approximates resources per family member. Squared income in millions lets logistic regression fit a curved relationship.

Logistic regression provides a simple linear comparison. A decision tree learns threshold rules and interactions. Limiting depth to five and requiring at least 20 records per leaf helps avoid fitting tiny groups. A random forest averages 150 trees with at least five records per leaf.

**Mean validation scores** are available at full precision in [comparison.csv](reports/comparison.csv).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always predict no purchase | .643 | .000 | .000 | .000 | .500 |
| Logistic regression | .772 | .789 | .497 | .608 | .758 |
| Logistic with added features | .776 | .796 | .507 | .617 | .763 |
| Random forest | .821 | .906 | .558 | .690 | .804 |
| Forest with added features | .825 | .915 | .563 | .697 | .808 |
| **Decision tree** | **.831** | **.909** | **.588** | **.713** | **.809** |

The added features modestly improved both paired comparisons. The decision tree using the original inputs had the highest mean ROC-AUC, measuring how well it ranks buyers ahead of non-buyers across thresholds. Its lead over the enhanced forest was only 0.0013, so another split could change the ranking. The selected pipeline was refitted on all 1,589 training rows.

### Final evaluation

At a purchase score of 0.50 or above, the model predicts a purchase. [Holdout results](reports/holdout.csv) use only the reserved records.

| Actual outcome | Predicted purchase | Predicted no purchase |
|---|---:|---:|
| Bought | 89 | 53 |
| Did not buy | 12 | 244 |

* **Accuracy 83.7%** means 333 correct classifications out of 398.
* **Precision 88.1%** means 89 of the 101 predicted buyers purchased.
* **Recall 62.7%** means the model found 89 of 142 actual buyers.
* **F1 0.733** combines precision and recall using their harmonic mean.
* **ROC-AUC 0.783** measures ranking quality, with 0.5 representing random ranking.

### Which factors mattered?

![Decrease in ROC-AUC when each input is shuffled](reports/importance.png)

Shuffling one input at a time across holdout customers breaks its relationship with the outcome. Averaged over ten shuffles, ROC-AUC fell most for annual income (0.272), age (0.067) and family size (0.037). The tree's first split separates incomes around INR 1,325,000. International travel showed a strong overall purchase difference, yet shuffling it did not affect this tree's ranking. Other inputs may capture overlapping information. A small negative importance indicates that shuffling improved the measured score and warrants checking on fresh data.

### Sample predictions

The complete inputs are in [customers.csv](data/customers.csv). Each score is the buyer fraction in the training leaf reached by that customer. Treat it as a model estimate with limited precision.

| Row | Age | Annual income (INR) | Family size | Purchase score | Likely to buy |
|---|---:|---:|---:|---:|---|
| 1 | 31 | 400,000 | 6 | 0.0909 | No |
| 2 | 28 | 1,550,000 | 4 | 0.9608 | Yes |
| 3 | 30 | 950,000 | 5 | 0.1660 | No |

### Limitations and next steps

The narrow age range and single historical offer limit generalization. Validate on a newer offer before applying the model elsewhere. To catch more buyers, compare lower thresholds on validation folds and track the extra false positives. Collecting trip duration and quoted premium could help distinguish similar profiles. Because health status is sensitive and showed weak predictive value, evaluate a version without it and compare error rates across customer groups before any operational use.
