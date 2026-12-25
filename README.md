# Medical Risk Detection System

## Overview
The **Medical Risk Detection System** is a Machine Learning project developed to demonstrate medical risk classification using patient-related input features.

The project uses a Random Forest Classifier to predict the target class based on the provided dataset.

## Technology Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Machine Learning Algorithm
The project evaluates multiple classification algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Random Forest Classifier
- Gradient Boosting
- Voting Classifier

**Selected Model:** Random Forest Classifier

## Features
- Machine Learning-based classification
- Multiple algorithm evaluation
- Patient input interface
- Prediction results
- Model probability output
- Interactive Streamlit web application

## Project Structure
```text
Medical-Risk-Detection/
│
├── app.py
├── train_model.py
├── model.pkl
├── requirements.txt
├── README.md
├── .gitignore
├── novagen_dataset.csv
└── Medical Risk Detection System.ipynb
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Medical-Risk-Detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

### 4. Open in browser
```text
http://localhost:8501
```

## Model Training
To train the model and generate the saved model file:

```bash
python train_model.py
```

This generates `model.pkl`.

## Deployment
The application is designed for deployment using Streamlit Community Cloud.

## Disclaimer
This project is developed for educational and demonstration purposes only. Its predictions are not medical diagnoses and should not be used for clinical decisions.