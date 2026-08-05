# 🎓 AI-Powered Scholarship Recommendation System

A sleek, Python-based web application built with Streamlit that acts as a personalized scholarship recommender. It uses a Machine Learning model (Decision Tree) to analyze a student's profile and recommend the most suitable scholarships from a database of over 200,000 entries.

---

## ✨ Features

- **Interactive UI**: A highly responsive, clean Streamlit interface with a sidebar for inputting student details.
- **Smart Filtering**: Automatically narrows down scholarships based on exact matches for Education Qualification, Gender, and Community.
- **Intelligent Fallback**: If a student's exact education level (e.g., 10th grade) has no matching scholarships, the system intelligently broadens the search to show other viable options, displaying a friendly warning.
- **AI Ranking Mechanism**: Uses a Scikit-Learn `DecisionTreeClassifier` to rank the filtered scholarships and calculate an `AI_Confidence` match score, ensuring the most relevant scholarships appear at the top.

---

## 🛠️ Technology Stack

- **Python 3**: The core programming language.
- **Streamlit**: Used for building the beautiful, interactive web dashboard.
- **Pandas**: Used for loading, cleaning, and filtering the `dataset_combined.csv` database.
- **Scikit-Learn**: Used for data encoding (`LabelEncoder`) and predictive ranking (`DecisionTreeClassifier`).

---

## 🧠 How the Logic Works

1. **Data Loading**: Upon launch, the app loads `dataset_combined.csv` using Pandas. The data is cached (`@st.cache_data`) to ensure lightning-fast performance across multiple searches.
2. **Model Training**: A Decision Tree model is trained on the dataset features (Education, Gender, Community, Religion, Percentage, Income) to predict the `Outcome`. The categorical data is transformed into numerical data using `LabelEncoder`.
3. **Filtering**: When a user submits their profile, the app uses exact-match filtering for Gender and Community, and substring matching for Education.
4. **Ranking (The AI Part)**: The filtered results are passed into the trained Decision Tree model (`predict_proba`). The model returns a probability score, which is converted into an `AI_Confidence` percentage. The results are then sorted descending by this confidence score.
5. **Deduplication**: Since the dataset may contain identical scholarship names with slight variations, `drop_duplicates` ensures the final output table is clean and unique.

---

## 🚀 How to Run Locally

### 1. Prerequisites
Ensure you have Python installed on your system.

### 2. Setup the Virtual Environment
It is highly recommended to run this project inside a virtual environment to manage dependencies.
```bash
# Create the virtual environment
python3 -m venv venv

# Activate the virtual environment (Mac/Linux)
source venv/bin/activate

# (For Windows users, use: venv\Scripts\activate)
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Make sure your requirements.txt includes `streamlit`, `pandas`, `scikit-learn`, and `openpyxl`)*

### 4. Run the Application
Launch the Streamlit server:
```bash
streamlit run app.py
```
The app will automatically open in your default web browser at `http://localhost:8501`.

---

## 📂 Project Structure

- `app.py`: The main Streamlit application file containing the UI and the ML logic.
- `dataset_combined.csv`: The core database of scholarships used for filtering and training.
- `requirements.txt`: The list of Python dependencies.
- `test_logic.py`: A local script to test the filtering and ML logic without spinning up the Streamlit server.
