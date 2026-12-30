# Income Classification

A supervised machine learning application that classifies whether an individual's annual income falls into the **`>50K`** or **`<=50K`** category based on demographic, employment, education, and financial attributes.

The repository contains a trained classification model, preprocessing artifacts, and a Streamlit interface for making predictions.

## Project Overview

Income classification is a binary classification task. The application accepts an individual's profile information, transforms the inputs to match the model's expected feature format, and predicts an income category.

- **Problem type:** Binary classification
- **Target classes:** `>50K` and `<=50K`
- **Interface:** Streamlit
- **Model artifacts:** Saved using Joblib

## Input Features

The application collects the following information:

| Category | Features |
|---|---|
| Demographic | Age, sex, race, native country |
| Employment | Workclass, occupation, hours worked per week |
| Education | Education level, education number |
| Personal status | Marital status, relationship |
| Financial | Final weight (`fnlwgt`), capital gain, capital loss |

The app also derives binary indicators for whether capital gain and capital loss are greater than zero.

## Repository Structure

```text
ML-Project-2_Income-Classification/
├── Income_Classification.pkl
├── Model_Columns.pkl
├── Scaler.pkl
├── app.py
└── requirements.txt
```

| File | Description |
|---|---|
| `Income_Classification.pkl` | Trained classification model |
| `Model_Columns.pkl` | Expected feature names and column order after encoding |
| `Scaler.pkl` | Fitted feature scaler |
| `app.py` | Streamlit application |
| `requirements.txt` | Required Python packages |

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/ML-Project-2_Income-Classification.git
cd ML-Project-2_Income-Classification
```

### 2. Create and activate a virtual environment (recommended)

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal. Enter the requested information and select **Classify** to view the predicted income category and the model's class probability.

## Prediction Workflow

The application follows these steps:

1. Collects demographic, employment, education, and financial inputs.
2. Creates binary features indicating the presence of capital gain and capital loss.
3. Applies `log1p` transformations to `fnlwgt`, capital gain, and capital loss.
4. One-hot encodes categorical variables.
5. Aligns the encoded input with the saved model feature columns.
6. Scales the feature values using the saved scaler.
7. Generates a class prediction and class probabilities.
8. Displays the predicted income bracket and the corresponding probability.

## Model Output

The application returns one of two categories:

- **`>50K`** — predicted income is greater than 50,000.
- **`<=50K`** — predicted income is 50,000 or less.

The confidence percentage shown by the app is the model's predicted probability for the selected class. It should not be interpreted as a guarantee that the classification is correct.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Notes and Limitations

- **Training materials:** The current repository contains the application and serialized model artifacts, but does not include the original training notebook or dataset. Consequently, the full training procedure, data source, model-selection process, and evaluation results cannot be independently verified from this repository alone.
- **Model performance:** No accuracy, precision, recall, F1-score, or ROC-AUC value is reported here because a verified evaluation result is not included.
- **Feature coverage:** The country and occupation options are fixed in the application. Inputs outside the listed options cannot be entered through the current interface.
- **Fairness:** Income predictions based on demographic attributes can reflect biases in historical data. This project is for educational demonstration and should not be used to make employment, lending, insurance, or other consequential decisions.
- **Serialized files:** Only load pickle/Joblib model files from sources you trust. Deserializing untrusted files can execute malicious code.

## Future Improvements

- Add the original dataset and a reproducible model-training notebook, subject to dataset licensing.
- Document the model type, training process, feature engineering, and validation strategy.
- Report evaluation metrics using a held-out test set.
- Add automated tests for preprocessing and prediction.
- Review the model for bias and assess performance across relevant subgroups.
- Make input choices and validation more robust.

---

This project is intended for educational and portfolio purposes.
