# About This Project

## Project Overview

The **Fake News Detection** project is a machine learning application designed to automatically classify news articles as **Fake** or **Real**. The system uses Natural Language Processing (NLP) to process text and train models that can detect fake news based on patterns in the language.

## How It Works

1. **Data Collection**: News data is collected in CSV format with 'text' and 'label' columns.
2. **Data Cleaning**: Text is preprocessed by converting to lowercase, removing special characters, and normalizing spaces.
3. **Feature Extraction**: Text is transformed into numerical features using **TF-IDF Vectorization**.
4. **Model Training**: A **Logistic Regression** classifier is trained on the vectorized text.
5. **Prediction**: New input news articles can be fed into the trained model to predict whether they are real or fake.

## User Interface

* A simple **Tkinter GUI** allows users to input news text.
* Users can click "Check News" to get an immediate prediction.
* Results are color-coded: **green for real**, **red for fake**.

## Project Purpose

* To provide a simple yet effective demonstration of fake news detection.
* Serve as a **portfolio project** showcasing data preprocessing, machine learning, and GUI development.
* Can be extended with more advanced models or deployed as a web application.

## Key Components

* `Train_model.py`: Trains the machine learning model and saves the trained model and vectorizer.
* `app.py`: GUI application for real-time news prediction.
* `data/`: Stores CSV datasets (ignored in Git).
* `src/`: Python source files for preprocessing, training, and prediction logic.
* `docs/`: Documentation and project architecture.

## Tech Stack

* Python
* Pandas & NumPy
* Scikit-learn (Logistic Regression, TF-IDF)
* Tkinter for GUI
* Pickle for model persistence
