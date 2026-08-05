# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import os

# Streamlit App Configuration
st.set_page_config(
    page_title="Indian Scholarship Recommender",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS for UI
st.markdown("""
<style>
    .main-title {
        font-size: 40px;
        color: #2e6c80;
        font-weight: bold;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-title {
        font-size: 20px;
        color: #555555;
        text-align: center;
        margin-bottom: 40px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🎓 Indian Scholarship Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Find the best scholarships matching your profile using AI</div>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    file_path = 'dataset_combined.csv'
    if not os.path.exists(file_path):
        if os.path.exists('dataset_combined.xlsx'):
            return pd.read_excel('dataset_combined.xlsx')
        return None
    df = pd.read_csv(file_path)
    return df

@st.cache_resource
def train_model(df):
    features = ['Education Qualification', 'Gender', 'Community', 'Religion', 'Annual-Percentage', 'Income']
    target = 'Outcome'

    # Drop rows with missing values
    ml_df = df[features + [target]].dropna()

    encoders = {}
    for col in features:
        le = LabelEncoder()
        ml_df[col] = le.fit_transform(ml_df[col].astype(str))
        encoders[col] = le

    X = ml_df[features]
    y = ml_df[target]

    model = DecisionTreeClassifier(max_depth=10, random_state=42)
    model.fit(X, y) # Training on full data for maximum knowledge
    
    return model, encoders, features

df = load_data()

if df is None:
    st.warning("⚠️ `dataset_combined.xlsx` not found in the directory. Please upload or place the dataset file in the app directory to continue.")
else:
    model, encoders, features = train_model(df)
    
    def get_all_applicable_scholarships(user_profile, df, model, encoders, features):
        """
        Searches the entire dataset for scholarships matching user criteria with flexible filtering.
        """
        search_df = df.copy()

        # Convert columns to string and handle NaN for safe searching
        for col in ['Community', 'Gender', 'Education Qualification']:
            search_df[col] = search_df[col].astype(str).fillna('')

        # 1. Flexible Community Filter
        comm_query = str(user_profile['Community'])
        community_mask = (
            search_df['Community'].str.contains(comm_query, case=False) |
            search_df['Community'].str.contains('All', case=False) |
            search_df['Community'].str.contains('General', case=False) |
            search_df['Community'].str.contains('OC', case=False)
        )

        # 2. Flexible Gender Filter (FIXED: Exact match so 'Male' doesn't match 'Fe-Male')
        gender_query = str(user_profile['Gender']).strip().lower()
        gender_mask = (
            (search_df['Gender'].str.lower().str.strip() == gender_query) |
            (search_df['Gender'].str.lower().str.strip() == 'all')
        )

        # 3. Education Filter
        edu_query = str(user_profile['Education Qualification'])
        edu_mask = search_df['Education Qualification'].str.contains(edu_query, case=False)

        # Apply filters and explicitly call .copy() to avoid SettingWithCopyWarning
        final_matches = search_df[community_mask & gender_mask & edu_mask].copy()

        # If no results found with education filter, broaden search
        if final_matches.empty:
            st.warning(f"⚠️ No scholarships found exactly for '{edu_query}'. Broadening search to show you other options.")
            final_matches = search_df[community_mask & gender_mask].copy()

        # 4. Use ML to rank results
        if not final_matches.empty:
            ranking_data = final_matches[features].copy()
            for col in features:
                ranking_data[col] = encoders[col].transform(ranking_data[col].astype(str))

            # Add a score based on AI prediction
            probs = model.predict_proba(ranking_data)[:, 1]
            final_matches.loc[:, 'AI_Confidence'] = (probs * 100).round(2)
            final_matches = final_matches.sort_values(by='AI_Confidence', ascending=False)

        return final_matches

    # Sidebar for inputs
    st.sidebar.header("📝 Student Profile")
    st.sidebar.markdown("Fill in your details to find the best scholarships.")
    
    with st.sidebar.form("profile_form"):
        edu = st.selectbox("Education Qualification", ["10th", "12th", "Undergraduate", "Postgraduate", "UG", "PG", "Diploma"])
        gen = st.selectbox("Gender", ["Male", "Female", "All"])
        comm = st.selectbox("Community", ["General", "OBC", "SC/ST", "Minority", "All"])
        
        submitted = st.form_submit_button("Find Scholarships 🔍")
        
    if submitted:
        profile = {
            'Education Qualification': edu,
            'Gender': gen,
            'Community': comm
        }
        
        with st.spinner("Analyzing profile and fetching recommendations..."):
            all_matches = get_all_applicable_scholarships(profile, df, model, encoders, features)
            
        st.write("---")
        st.subheader(f"🎯 Recommendations for {edu} Student ({comm})")
        
        if not all_matches.empty:
            all_matches = all_matches.drop_duplicates(subset=['Name'])
            st.success(f"Found {len(all_matches)} scholarships you might be eligible for.")
            
            # Displaying as a neat dataframe
            display_df = all_matches[['Name', 'Education Qualification', 'Community', 'Gender', 'AI_Confidence']].head(15)
            
            # Format dataframe
            st.dataframe(
                display_df,
                column_config={
                    "Name": st.column_config.TextColumn("Scholarship Name", width="large"),
                    "AI_Confidence": st.column_config.ProgressColumn(
                        "AI Match Confidence (%)",
                        format="%f",
                        min_value=0,
                        max_value=100,
                    ),
                },
                hide_index=True,
                use_container_width=True
            )
        else:
            st.error("No exact matches found. Try adjusting your filters or check if the dataset has 'All' categories.")
