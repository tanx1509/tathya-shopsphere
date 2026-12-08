# Tathya 4.0 | ShopSphere Customer Experience Analytics

A leakage-safe machine learning and decision framework for identifying customers at higher risk of dissatisfaction due to delivery friction, and translating the analysis into a controlled operational intervention.

## Overview

### NATIONAL RUNNERS' UP GOA INSTITUTE OF MANAGEMENT

This project analyses customer experience data from ShopSphere to answer:

> Can customer data identify where delivery-related friction is concentrated, and can those insights support a measurable business intervention?

Rather than treating ML as a black-box prediction exercise, this project connects:

- Data-quality and leakage auditing
- Exploratory customer and delivery analysis
- Feature engineering
- Model benchmarking
- Out-of-fold validation
- Final holdout evaluation
- Priority-segment identification
- Controlled pilot design

The objective was to support prioritisation and diagnosis, not to automate decisions about individual customers.

## Key Results

- Analysed **1,512 customer records**
- Built an approved feature representation with **23 features**
- Used **1,210 development rows** and a separate **214-row final holdout**
- Benchmarked linear, bagging, boosting, external boosting and neural-network models
- Selected **LightGBM** as the final model through out-of-fold evaluation
- Achieved an overall final holdout **MAE of 0.401**
- Identified a priority segment of **387 customers**
- Priority customers showed an approximately **3.3x higher at-risk rate** than non-priority customers
- Proposed a region-stratified **30-day Delivery Control pilot**

## Analytical Approach

### 1. Data-quality audit

Before modelling, the analysis checked:

- Missing values
- Duplicate records
- Identifier repetition
- Invalid rating ranges
- Potential target leakage
- Outcome distribution and ceiling effects

### 2. Feature engineering

The final feature representation included:

- Customer profile attributes
- Purchase behaviour
- Delivery and experience ratings
- Aggregated experience measures
- Delivery-related interaction features

The engineered representation was evaluated against the raw feature set using the same validation protocol.

### 3. Model benchmarking

The following model families were compared:

- Mean and median baselines
- Ridge Regression
- Elastic Net
- Random Forest
- Extra Trees
- Gradient Boosting
- Histogram Gradient Boosting
- XGBoost
- CatBoost
- LightGBM
- MLP neural network

The primary selection metric was:

```text
Composite MAE = (Overall MAE + Priority-Segment MAE) / 2
```

This ensured that model selection considered both general accuracy and performance within the customer segment most relevant to intervention.

### 4. Leakage-safe validation

The final holdout set remained untouched until model selection was complete.

The process used:

- Locked development and holdout splits
- Three-fold cross-validation
- Out-of-fold predictions
- Explicit feature-order checks
- Target-exclusion checks
- A final one-time holdout evaluation

A LightGBM-CatBoost blend was rejected because its improvement over the best single model was only **0.000679**, below the predefined meaningful-improvement threshold of **0.01**.

## Important Model Limitation

The final LightGBM model achieved:

- Overall holdout MAE: **0.401**
- Priority-segment MAE: **0.723**
- Non-priority MAE: **0.296**

This showed that the model was useful for broad prioritisation and diagnosis, but less precise for distinguishing individual customers within the highest-risk segment.

Therefore, the model was not positioned as an automated churn or dissatisfaction decision engine.

## Business Recommendation: Delivery Control

The analysis found that delivery friction was consistently associated with lower satisfaction across all five regions.

Delivery was selected as the intervention area because it was:

- Actionable within the challenge constraints
- Operationally measurable
- Suitable for a controlled pilot
- Less dependent on discounts or permanent headcount

The proposed Delivery Control pilot includes:

- Scan-gap and ETA-risk rules
- Existing SMS, WhatsApp or app-trigger integration
- One-tap issue reporting
- Regional exception queues
- Plain-language customer messages
- Alert-accuracy and false-positive monitoring
- Daily customer-feedback review

### Pilot Design

- Audience: **387 priority customers**
- Treatment: Delivery Control workflow
- Control: Existing customer experience
- Allocation: Region-stratified randomisation
- Treatment group: **193 customers**
- Control group: **194 customers**
- No discounts or permanent support team required

The pilot would determine whether improved delivery visibility and exception handling actually improve customer satisfaction before scaling.

## Main Findings

1. Delivery friction is visible across all five regions.
2. The opportunity is concentrated rather than universal.
3. Delivery, product quality and value-for-money are comparable satisfaction drivers.
4. Delivery was selected because it was the most actionable lever.
5. Feature engineering improved the modelling representation without changing the target.
6. Offline model performance alone is insufficient to justify automated customer decisions.
7. A controlled pilot is required to establish causal impact.

## Repository Structure

```text
.
├── Tathya_TanishqSethi.ipynb
├── TanishqSethi_ChallengeA_Tathya.pdf
└── README.md
```

The raw challenge dataset is not included. The notebook expects the CSV to be uploaded at runtime.

## How to Run

Open the notebook in Google Colab and upload the challenge CSV when prompted.

Install the required libraries if needed:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm catboost xgboost
```

The notebook uses:

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- LightGBM
- CatBoost
- XGBoost

## Limitations and Next Steps

This project uses observational customer data, so the analysis does not establish that delivery friction causally causes dissatisfaction.

Before production deployment, the workflow would require:

- External validation on future data
- Drift monitoring
- Subgroup performance analysis
- Privacy and data-protection review
- Human review of model-supported interventions
- A controlled pilot to measure causal impact

The central lesson from the project was that a useful ML system is not defined only by its predictive score. It must also identify a meaningful opportunity, expose its limitations, and support a decision that can be measured in the real world.
