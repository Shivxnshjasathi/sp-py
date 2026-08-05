import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import os

def load_data():
    file_path = 'dataset_combined.csv'
    return pd.read_csv(file_path)

def train_model(df):
    features = ['Education Qualification', 'Gender', 'Community', 'Religion', 'Annual-Percentage', 'Income']
    target = 'Outcome'
    ml_df = df[features + [target]].dropna()
    encoders = {}
    for col in features:
        le = LabelEncoder()
        ml_df[col] = le.fit_transform(ml_df[col].astype(str))
        encoders[col] = le
    X = ml_df[features]
    y = ml_df[target]
    model = DecisionTreeClassifier(max_depth=10, random_state=42)
    model.fit(X, y)
    return model, encoders, features

df = load_data()
model, encoders, features = train_model(df)

def test_search(edu, gender, comm):
    user_profile = {
        'Education Qualification': edu,
        'Gender': gender,
        'Community': comm,
        'Religion': 'Muslim',
        'Annual-Percentage': '60-70',
        'Income': 'Below 1L'
    }
    
    search_df = df.copy()
    for col in ['Community', 'Gender', 'Education Qualification']:
        search_df[col] = search_df[col].astype(str).fillna('')

    comm_query = str(user_profile['Community'])
    community_mask = (
        search_df['Community'].str.contains(comm_query, case=False) |
        search_df['Community'].str.contains('All', case=False) |
        search_df['Community'].str.contains('General', case=False) |
        search_df['Community'].str.contains('OC', case=False)
    )

    gender_query = str(user_profile['Gender']).strip().lower()
    gender_mask = (
        (search_df['Gender'].str.lower().str.strip() == gender_query) |
        (search_df['Gender'].str.lower().str.strip() == 'all')
    )

    edu_query = str(user_profile['Education Qualification'])
    edu_mask = search_df['Education Qualification'].str.contains(edu_query, case=False)

    final_matches = search_df[community_mask & gender_mask & edu_mask].copy()

    if final_matches.empty:
        final_matches = search_df[community_mask & gender_mask].copy()

    if not final_matches.empty:
        ranking_data = final_matches[features].copy()
        for col in features:
            ranking_data[col] = encoders[col].transform(ranking_data[col].astype(str))
        probs = model.predict_proba(ranking_data)[:, 1]
        final_matches.loc[:, 'AI_Confidence'] = (probs * 100).round(2)
        final_matches = final_matches.sort_values(by='AI_Confidence', ascending=False)
        
    print(f"\n--- Results for {edu}, {gender}, {comm} ---")
    print(f"Total Matches: {len(final_matches)}")
    if not final_matches.empty:
        print(final_matches[['Name', 'Education Qualification', 'Community', 'Gender', 'AI_Confidence']].head())

test_search("10th", "Male", "General")
test_search("PG", "Female", "General")
