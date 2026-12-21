# Beyond the 40-Yard Dash
### NFL Rookie Performance Prediction | NFL Big Data Bowl 2027

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-scikit--learn-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-Regression-green)
![Statistics](https://img.shields.io/badge/Statistics-Bootstrap-purple)
![Status](https://img.shields.io/badge/Status-Analysis_Completed-success)

## Project Overview

Two wide receivers completed the middle 25 yards of the NFL
Combine Gauntlet drill at almost identical speeds.

One averaged 8.49 yards per second, while the other averaged
8.51 yards per second. Their movement patterns were considerably
different.

Would those differences help predict which receiver creates
more separation from defenders during his rookie NFL season?

I built this project to investigate whether movement patterns
extracted from 10 Hz player tracking data provide additional
predictive information beyond traditional NFL Combine measurements.

The analysis covers three draft classes from 2023 to 2025 and
combines movement analytics, statistical modelling, feature
engineering and temporal validation.

---

## Key Results

| Metric | Result |
|---|---:|
| NFL draft classes analysed | 3 |
| Wide receivers tracked | 106 |
| Gauntlet attempts | 198 |
| Candidate movement features | 26 |
| Development receivers with NFL outcomes | 56 |
| Development NFL routes | 11,032 |
| Holdout NFL routes | 3,701 |
| Total eligible NFL routes | 14,733 |
| Holdout receivers evaluated | 23 |
| Bootstrap repetitions | 10,000 |
| Best receiver-level MAE | 0.1443 yards |
| MAE reduction against zero baseline | 22.17% |

The traditional six-measurement model achieved the lowest
mean absolute error on the 2025 holdout.

Gauntlet movement measurements demonstrated repeatability
across opposite-direction runs. Their additional predictive
value for rookie separation remained uncertain.

---

## Problem Statement

NFL teams invest significant resources in evaluating prospects
before the draft. Traditional Combine measurements capture
physical characteristics, sprint speed and explosiveness.

Player tracking data provides an opportunity to investigate
how athletes move during position-specific drills.

This project investigates four research questions.

1. Can meaningful movement characteristics be extracted from
   NFL Combine tracking data?
2. Are these characteristics consistent across repeated attempts?
3. Do they capture information beyond traditional sprint testing?
4. Can they improve predictions of rookie NFL performance?

---

## Project Summary Using the STAR Method

### Situation

Traditional scouting measurements provide limited information
about how receivers move while performing position-specific tasks.

The NFL Combine Gauntlet drill provides an opportunity to study
movement while receivers handle passes from alternating sides.

### Task

Develop a reproducible analytical framework that measures
receiver movement and evaluates its relationship with
regular-season NFL performance.

### Action

- Processed high-frequency player tracking data.
- Standardised movement direction across drill attempts.
- Engineered 26 movement characteristics.
- Evaluated feature repeatability using paired measurements.
- Investigated feature redundancy and measurement noise.
- Developed a LightGBM model for expected separation.
- Built precision-weighted Ridge regression models.
- Reserved the 2025 NFL outcomes for final evaluation.
- Quantified predictive uncertainty using paired bootstrapping.

### Result

The traditional Combine model achieved a mean absolute error
of 0.1443 yards on the 2025 holdout, representing a 22.17%
reduction compared with predicting zero separation over expectation.

Adding Gauntlet features increased observed MAE by 6.86%.
Receiver rankings improved slightly, although the confidence
intervals included zero.

The findings support further investigation of movement
characteristics for scouting and film review.

---

## Technology Stack

| Technology | Application |
|---|---|
| Python | End-to-end implementation |
| Pandas | Data processing and aggregation |
| NumPy | Numerical computation |
| SciPy | Statistical analysis |
| Scikit-learn | Preprocessing and regression |
| LightGBM | Expected separation modelling |
| XGBoost | Model benchmarking |
| CatBoost | Model benchmarking |
| Matplotlib | Data visualisation |
| Seaborn | Exploratory analysis |
| Joblib | Model persistence |
| Jupyter Notebook | Research and experimentation |
| Kaggle | Dataset and execution environment |

---

## Dataset

**Source:** [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data)

The project uses eight competition data files.

| Dataset | Description |
|---|---|
| players.csv | Player information and draft classes |
| combine_results.csv | Traditional Combine measurements |
| combine_tracking.csv | High-frequency drill tracking |
| games.csv | NFL game information |
| player_play.csv | Player-level route information |
| game_tracking_2023.csv | 2023 NFL tracking events |
| game_tracking_2024.csv | 2024 NFL tracking events |
| game_tracking_2025.csv | 2025 holdout tracking events |

### Dataset Distribution

| Draft Year | WR Prospects | Gauntlet Runs | Eligible NFL Receivers | NFL Routes |
|---|---:|---:|---:|---:|
| 2023 | 38 | 69 | 29 | 6,536 |
| 2024 | 31 | 58 | 27 | 4,496 |
| 2025 | 37 | 71 | 23 | 3,701 |
| **Total** | **106** | **198** | **79** | **14,733** |

The original competition datasets are excluded from this
repository. Access them through an authorised Kaggle account.

---

## Project Architecture

```mermaid
flowchart TD
    A[NFL Combine Tracking] --> B[Data Cleaning]
    B --> C[Movement Normalisation]
    C --> D[Feature Engineering]
    D --> E[Reliability Analysis]
    E --> F[Feature Selection]

    G[NFL Regular Season Data] --> H[Route Processing]
    H --> I[LightGBM Context Model]
    I --> J[Separation Over Expectation]

    F --> K[Weighted Ridge Regression]
    J --> K
    L[Traditional Combine Tests] --> K

    K --> M[2025 Holdout Evaluation]
    M --> N[Paired Bootstrap Analysis]
    N --> O[Scouting Recommendations]
```

---

## 1. Data Cleaning and Preprocessing

The initial stage focused on understanding the structure
and quality of the tracking data.

### Data Quality Checks

- Missing values
- Duplicate records
- Invalid timestamps
- Tracking frame consistency
- Player and event identification
- Movement direction
- Coordinate validity
- Route eligibility
- Missing performance measurements

Player tracking records were separated from ball tracking
records before movement feature extraction.

Each drill attempt was identified using its player and event
identifiers.

---

## 2. Movement Feature Engineering

The Gauntlet drill requires receivers to move across the field
while handling passes from alternating directions.

I normalised opposite-direction attempts and extracted
movement characteristics using a common coordinate system.

### Movement Segmentation

| Segment | Distance |
|---|---|
| Acceleration segment | 5–15 yards |
| Primary running segment | 15–40 yards |
| Core running segment | 20–35 yards |

The earliest detected finishing turn in the development
sample occurred at 43.17 yards.

The primary segment therefore excluded the detected
finishing turns in those development attempts.

### Engineered Features

A total of 26 candidate features were developed across
multiple movement categories.

| Category | Example Features |
|---|---|
| Sustained speed | Mean speed, minimum speed, forward speed |
| Acceleration | Acceleration rate, speed gain |
| Speed consistency | Standard deviation, coefficient of variation |
| Directional movement | Mean absolute heading, heading variability |
| Lateral movement | Lateral RMS, maximum deviation, drift |
| Path efficiency | Movement path efficiency |
| Segment performance | Segment duration, interval speeds |
| Speed maintenance | Late speed retention, speed change |

### Final Selected Features

#### Forward Speed

Measures how quickly a receiver progresses through the
primary running segment.

$$
ForwardSpeed = \frac{25}{t_{40}-t_{15}}
$$

Where:

- $t_{15}$ represents the time at the 15-yard crossing.
- $t_{40}$ represents the time at the 40-yard crossing.

#### Mean Absolute Heading

Measures the average movement angle away from the forward
direction.

$$
MAH = \frac{1}{N}\sum_{i=1}^{N}|\theta_i|
$$

Where:

- $\theta_i$ represents the movement angle over a one-yard interval.
- $N$ represents the number of intervals.

Higher values indicate greater directional deviation.

The metric alone cannot establish whether a movement
adjustment was beneficial or caused by throw placement.

---

## 3. Feature Reliability Analysis

Before using movement features for prediction, I investigated
whether they remained consistent across repeated attempts.

The reliability analysis included:

- 58 receivers with opposite-direction attempts
- 26 candidate movement features
- 3,000 bootstrap repetitions
- Within-class Spearman rank correlation
- Concordance correlation coefficient
- Relative measurement noise

### Reliability Results

| Feature | Spearman ρ | 95% Confidence Interval |
|---|---:|---|
| Forward speed | 0.6519 | [0.4136, 0.7994] |
| Mean absolute heading | 0.6336 | [0.4104, 0.7867] |

### Key Findings

- 20 features had bootstrap intervals entirely above zero.
- 17 features achieved repeatability of at least 0.50.
- Minimum speed achieved the highest observed repeatability.
- Forward speed demonstrated the strongest ranking stability
  across alternative segment definitions.

---

## 4. Segmentation Sensitivity Analysis

Feature measurements can depend on the selected movement
boundaries.

I evaluated seven alternative segment definitions.

| Window | Length |
|---|---:|
| 15–40 yards | 25 yards |
| 12–40 yards | 28 yards |
| 18–40 yards | 22 yards |
| 15–37 yards | 22 yards |
| 15–42 yards | 27 yards |
| 18–37 yards | 19 yards |
| 20–35 yards | 15 yards |

This produced 889 reconstructed attempt-window measurements.

### Findings

- 92.91% of baseline minimum-speed observations occurred
  within two yards of a segment boundary.
- Forward speed achieved a minimum ranking agreement of
  0.9832 across alternative windows.
- Mean absolute heading retained a minimum ranking
  agreement of 0.9481.

These results informed the final feature selection.

---

## 5. Comparison with Traditional Combine Tests

I investigated whether Gauntlet movement measurements
were associated with conventional sprint testing.

| Comparison | Spearman Correlation |
|---|---:|
| Forward speed vs 40-yard dash | 0.0332 |
| Mean absolute heading vs 40-yard dash | 0.0788 |

The observed rank correlations were close to zero.

### Conditional Repeatability

| Measurement | Correlation |
|---|---:|
| Forward speed after sprint adjustment | 0.6389 |
| Heading after sprint adjustment | 0.6675 |
| Heading after sprint and Gauntlet speed adjustment | 0.6618 |

These results suggest that the drill captures repeatable
movement information beyond the measured sprint times.

A separate predictive evaluation was required to determine
whether that information improved NFL forecasts.

---

## 6. Developing the NFL Performance Target

Raw separation is influenced by route design, coverage,
defensive positioning and quarterback timing.

I developed a contextual model to estimate how much
separation a receiver would typically have under similar
game conditions.

### Separation Over Expectation

$$
SOE = ObservedSeparation - ExpectedSeparation
$$

### Example

| Measurement | Value |
|---|---:|
| Observed separation | 3.4 yards |
| Expected separation | 2.8 yards |
| Separation over expectation | +0.6 yards |

A positive SOE indicates more separation than the model
expected for that situation.

Receiver-level SOE is calculated by averaging eligible
route-level residuals.

$$
SOE_{receiver} = \frac{1}{n}\sum_{i=1}^{n}SOE_i
$$

### Context Model

The final context model used LightGBM regression with
13 input features.

- Defensive cushion
- Time to throw
- Route type
- Man or zone coverage
- Receiver alignment
- Offensive formation
- Motion at the snap
- Route and coverage interaction
- Missing cushion indicator
- Missing throw-time indicator
- Team coverage type
- Distance to the goal line
- Red-zone indicator

### 2025 Route-Level Model Performance

| Metric | Result |
|---|---:|
| Routes | 3,701 |
| MAE | 1.32109 yards |
| RMSE | 1.74112 yards |
| R² | 0.29951 |
| Mean SOE | −0.00905 yards |

The context model explained approximately 30% of the
variation in observed route-level separation.

---

## 7. Model Development

Several machine learning algorithms were evaluated during
the development of the contextual separation model.

- Ridge Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

LightGBM was selected for the final route context model.

Precision-weighted Ridge regression was used for
receiver-level forecasting.

### Why Ridge Regression?

The final receiver training dataset contained 56 receivers.

Ridge regression provided a practical approach to managing
correlated predictors and controlling model complexity
with a relatively small training sample.

The final regularisation parameter was:

$$
\alpha = 10
$$

### Receiver-Level Model Configurations

| Model | Features |
|---|---:|
| Traditional Combine | 6 |
| Traditional + Heading | 7 |
| Traditional + Speed and Heading | 8 |

### Traditional Measurements

- Height
- Weight
- 40-yard dash
- 10-yard split
- Vertical jump
- Broad jump

### Training Pipeline

```python
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    Ridge(alpha=10.0)
)

model.fit(
    X_train,
    y_train,
    ridge__sample_weight=training_weights
)

predictions = model.predict(X_test)
```

This snippet illustrates the receiver training pipeline.
The complete implementation is available in the notebook.

---

## 8. Reliability-Aware Training

Some receivers participated in hundreds of NFL routes,
while others participated in only a few.

A performance estimate based on two routes carries
considerably more uncertainty than an estimate based
on several hundred routes.

I estimated variance at three levels.

- Route-level variance
- Game-level variance
- Between-receiver variance

These estimates were used to construct precision-based
training weights.

Receivers with more precise performance measurements
received greater influence during training.

Every eligible receiver received equal weight during
the final evaluation.

---

## 9. Temporal Validation

The project follows a chronological validation strategy
to simulate forecasting performance for a later draft class.

| Dataset | Purpose |
|---|---|
| 2023 | Initial model development |
| 2024 | Development validation and model refinement |
| 2023–2024 | Final model training |
| 2025 | Retrospective holdout evaluation |

### Data Leakage Prevention

- Receiver-level grouped cross-validation
- Removal of shared plays between training and validation folds
- Training-only preprocessing
- Separate development and holdout outcomes
- Saved model checkpoints
- Prediction locking before constructing 2025 SOE
- SHA-256 checkpoint verification
- Fixed predictions during final bootstrap evaluation

The 2025 forecasts were generated using Combine information
before calculating the corresponding NFL performance targets.

### Holdout Coverage

| Category | Receivers |
|---|---:|
| Receivers with predictions | 37 |
| Receivers with eligible outcomes | 23 |
| Receivers without eligible routes | 14 |
| Receivers with at least 20 routes under both definitions | 18 |

Missing outcomes were excluded from scoring.

---

## 10. Final Model Performance

### 2025 Holdout Results

| Model | MAE ↓ | RMSE ↓ | R² ↑ | Spearman ρ ↑ |
|---|---:|---:|---:|---:|
| Zero baseline | 0.185416 | 0.210973 | -0.001143 | N/A |
| Traditional Combine | **0.144307** | 0.185530 | 0.225775 | 0.492095 |
| Traditional + Speed and Heading | 0.154200 | **0.183827** | **0.239918** | 0.519763 |
| Traditional + Heading | 0.150367 | 0.184253 | 0.236396 | **0.532609** |

All error measurements are expressed in yards.

### Relative MAE Improvement

The traditional model achieved a 22.17% reduction in
mean absolute error against the zero-SOE baseline.

$$
Improvement =
\frac{0.185416 - 0.144307}{0.185416}
\times 100
$$

$$
Improvement \approx 22.17\%
$$

Adding both Gauntlet measurements increased observed
MAE by 6.86% relative to the traditional model.

The augmented model produced slightly better receiver
rankings and a marginally lower RMSE in the primary sample.

---

## 11. Statistical Validation

I implemented paired receiver-level bootstrapping to
quantify the uncertainty surrounding model differences.

### Bootstrap Configuration

| Parameter | Value |
|---|---|
| Repetitions | 10,000 |
| Confidence level | 95% |
| Random seed | 49 |
| Resampling unit | Receiver |
| Model refitting | Disabled |

### Primary Hypothesis

Do Gauntlet speed and heading improve receiver-level
predictions beyond traditional Combine measurements?

### Bootstrap Results

| Metric | Observed Gain | 95% Confidence Interval |
|---|---:|---|
| MAE reduction | -0.009893 | [-0.025039, 0.004943] |
| Spearman improvement | +0.027668 | [-0.143150, 0.227659] |

Positive gains favour the augmented model.

Both confidence intervals include zero.

The evaluation provided insufficient evidence to establish
that adding Gauntlet measurements improves performance
over traditional Combine measurements.

---

## 12. Sensitivity Analysis

To investigate whether the conclusions depended on the
definition of NFL performance, I evaluated two outcomes.

### T3 — All Eligible Routes

Includes all eligible identified routes on completed,
incomplete and intercepted forward passes.

### T2 — Common Routes

Excludes the following route types:

- Screens
- Flats
- Wheels
- Angles

Both targets were evaluated on all eligible receivers
and a higher-volume subset.

### Results Across Eight Comparisons

| Observation | Result |
|---|---:|
| Positive observed MAE gains | 0/8 |
| Positive observed ranking gains | 8/8 |
| MAE intervals excluding zero | 0/8 |
| Ranking intervals excluding zero | 0/8 |

These comparisons share observations and represent
related sensitivity checks.

---

## 13. Key Research Findings

### Finding 1 — Sprint speed and Gauntlet speed

The correlation between 40-yard dash time and Gauntlet
forward speed was approximately 0.033.

This suggests that sprint performance alone provides
limited information about the pace receivers maintain
during the drill in this sample.

### Finding 2 — Repeatable movement characteristics

Forward speed and mean absolute heading demonstrated
moderate repeatability across opposite-direction attempts.

### Finding 3 — Measurement sample size matters

Increasing the number of sampled routes from five to
50 per season half reduced the average absolute difference
between early and late SOE estimates by approximately 69.5%.

### Finding 4 — Additional features require validation

The Gauntlet features demonstrated measurement reliability,
but their incremental predictive value remained uncertain.

This was one of the most important findings of the project.

---

## 14. Practical Scouting Recommendations

Based on the observed results, I would recommend using
Gauntlet movement data to support targeted film review.

A scouting team could:

1. Identify receivers with similar forward speeds and
   different movement paths.
2. Review both Gauntlet attempts.
3. Examine whether throw placement influenced movement.
4. Compare relevant NFL routes under similar coverage.
5. Track recurring movement adjustments over time.
6. Record the number of comparable observations.

Further validation is required before incorporating these
measurements into a formal receiver grading system.

---

## 15. Notebook Structure

The complete research notebook contains 63 code cells.

| Cells | Analysis |
|---|---|
| 01–07 | Data loading and quality checks |
| 08–15 | Tracking analysis and exploratory movement features |
| 16–20 | NFL route construction |
| 21–25 | Machine learning benchmarking |
| 26–31 | Context model development |
| 32–35 | Target reliability and measurement precision |
| 36 | Out-of-sample target construction |
| 37–38 | Gauntlet movement feature engineering |
| 39 | Feature repeatability analysis |
| 40 | Segmentation sensitivity |
| 41 | Feature redundancy analysis |
| 42 | Traditional sprint comparison |
| 43 | Temporal prediction development |
| 44 | Receiver influence analysis |
| 45 | Reliability-aware modelling |
| 46 | Alternative target validation |
| 47 | Individual feature contribution |
| 48 | Training uncertainty analysis |
| 49 | Final receiver model training |
| 50 | Holdout prediction locking |
| 51 | Final context model training |
| 52–54 | Holdout outcome construction |
| 55 | Final holdout evaluation |
| 56 | Bootstrap uncertainty analysis |
| 57–62 | Publication figures |
| 63 | Reproducibility checks and export |

---

## 16. Installation and Reproduction

### Install Dependencies

```bash
pip install jupyterlab pandas numpy scipy matplotlib seaborn scikit-learn lightgbm xgboost catboost joblib pillow kagglehub
```

### Run Locally

Download the competition data through Kaggle.

Set the dataset directory in the first notebook cell.

```python
DATA_DIR = r"D:\\nfl\\competition"
```

Alternatively, configure the environment variable before
starting Jupyter.

```powershell
$env:NFL_DATA_DIR = "D:\\nfl\\competition"
```

Start JupyterLab.

```bash
python -m jupyter lab
```

Open `Gauntlet.ipynb` and execute all cells sequentially.

### Run on Kaggle

1. Open the NFL Big Data Bowl 2027 competition.
2. Accept the competition rules.
3. Create or import the notebook.
4. Attach the competition dataset.
5. Run all cells sequentially.
6. Verify the final validation output in Cell 63.

### Detailed Diagnostics

Enable intermediate exploratory outputs using:

```python
SHOW_DIAGNOSTICS = True
```

Keep this disabled when preparing public outputs containing
individual-level data.

---

## 17. Reproducibility

The project incorporates several reproducibility checks.

- Fixed random seeds
- Model checkpoint verification
- Prediction reproduction
- Feature schema validation
- Duplicate receiver checks
- Temporal target validation
- Bootstrap configuration verification
- Aggregate result export

The final notebook cell verifies the reported primary
estimates and exports six figures and four aggregate
results tables with a manifest.

---

## 18. Limitations

- The primary holdout contains only 23 eligible receivers.
- Fourteen prospects had no eligible NFL routes.
- Only three draft classes were available.
- Receiver performance can be influenced by coaching,
  quarterback decisions and offensive schemes.
- Separation over expectation depends on the selected
  context model.
- The final bootstrap intervals condition on fixed models.
- The analysis evaluates one aspect of rookie receiving
  performance.
- Observational associations cannot establish causality.

These limitations restrict how broadly the findings can
be generalised.

---

## 19. Future Improvements

- Validate the methodology on additional draft classes.
- Incorporate ball trajectories and pass placement.
- Analyse route-specific receiver movement.
- Investigate defensive matching and quarterback effects.
- Explore hierarchical statistical models.
- Evaluate movement characteristics across other positions.
- Develop an interactive scouting dashboard.
- Investigate alternative measures of rookie performance.

---

## Skills Demonstrated

- Exploratory Data Analysis
- Data Cleaning and Validation
- Time-Series Feature Engineering
- Sports Analytics
- Statistical Modelling
- Machine Learning
- Regression Analysis
- Feature Selection
- Cross-Validation
- Bootstrap Confidence Intervals
- Measurement Reliability
- Model Interpretability
- Data Leakage Prevention
- Sensitivity Analysis
- Data Visualisation
- Research Communication

---

## Conclusion

This project started with a simple question.

Does the way a receiver moves through the Combine
Gauntlet help predict how much separation he creates
during his rookie NFL season?

The results revealed that Gauntlet movement characteristics
are moderately repeatable and have weak observed correlations
with traditional sprint times.

However, these characteristics did not demonstrate a clear
improvement in receiver-level prediction accuracy beyond
traditional Combine measurements.

The most valuable lesson from this project was learning
to evaluate a promising feature through measurement quality,
out-of-sample performance and statistical uncertainty
before recommending its practical use.

---

## Data Attribution

Michael Lopez, Ally Blake, Tom Bliss, Addison Howard
and Paul Mooney.

[NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027)

National Football League and Kaggle, 2026.

Competition data is subject to its original licence
and competition rules.

---

## Author

**Saurav**

Mathematics & Computing | BIT Mesra

Interests in Machine Learning, Data Science,
Statistical Modelling and Predictive Analytics.

[GitHub](https://github.com/S-A-U-R-A-V-48)
