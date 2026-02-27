# Explainable AI-Based SMS Scam Detection System

## Project Overview
This project implements an Explainable AI system for detecting SMS spam using Natural Language Processing (NLP) techniques and Logistic Regression.

The system classifies messages as Spam or Ham (legitimate) and provides interpretability by highlighting important words influencing the prediction.

## Features
- Real-time SMS spam detection
- Spam probability calculation
- Risk level classification (Low / Medium / High)
- Explainable AI (Feature weight analysis)
- Confusion matrix visualization
- Interactive web interface using Streamlit

## Technologies Used
- Python
- Scikit-learn
- Pandas
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Plotly
- Joblib

## Project Structure
- main.py → Model training and evaluation
- app.py → Streamlit web application
- scam_model.pkl → Trained model
- vectorizer.pkl → TF-IDF vectorizer
- confusion_matrix.pkl → Model evaluation data
- requirements.txt → Project dependencies

## How to Run the Project

1. Install dependencies:
   pip install -r requirements.txt

2. Run the application:
   streamlit run app.py

## Internship Details
AICTE – IBM SkillsBuild – Edunet Foundation  
6-Week Virtual Internship (Artificial Intelligence)

---

Developed by Harshith K