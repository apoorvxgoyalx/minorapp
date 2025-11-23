"""
Sustainable Hotel Recommendation System - Streamlit App
========================================================

A web-based interface for the sustainable hotel recommendation system.

Installation:
-------------
pip install pandas numpy scikit-learn scipy streamlit

Usage:
------
streamlit run app.py

Make sure hotels.csv is in the same directory.

Author: ML Engineer
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Sustainable Hotel Recommender",
    page_icon="🏨",
    layout="wide"
)

# Sustainability score weights
ALPHA_DENSITY = 0.4
BETA_ECO = 0.3
GAMMA_RATING = 0.3

# Eco keywords
ECO_KEYWORDS = [
    "eco", "green", "sustainable", "sustainability", "solar", "recycle",
    "recycling", "organic", "local food", "renewable", "energy-saving",
    "rainwater harvesting", "eco-friendly", "environment", "carbon",
    "biodiversity", "conservation", "zero waste", "composting"
]

# ============================================================================
# HELPER FUNCTIONS (same as main script)
# ============================================================================

def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load and clean hotels data."""
    df = pd.read_csv(filepath, low_memory=False)
    
    # Drop rows with critical missing values
    critical_cols = ['property_id', 'property_name', 'city']
    df = df.dropna(subset=critical_cols)
    
    # Fill numeric columns with median
    numeric_cols = ['hotel_star_rating', 'site_review_rating', 
                    'site_review_count', 'guest_recommendation']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col].fillna(df[col].median(), inplace=True)
    
    # Fill text columns with empty strings
    text_cols = ['hotel_description', 'hotel_facilities', 'room_facilities',
                 'additional_info', 'point_of_interest', 'locality', 
                 'zone', 'state', 'province']
    for col in text_cols:
        if col in df.columns:
            df[col].fillna('', inplace=True)
    
    df['property_id'] = df['property_id'].astype(str)
    
    return df

def calculate_density_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate hotel density at city and locality levels."""
    city_counts = df['city'].value_counts()
    df['city_density'] = df['city'].map(city_counts)
    
    df['city_locality'] = df['city'] + '_' + df['locality']
    locality_counts = df['city_locality'].value_counts()
    df['locality_density'] = df['city_locality'].map(locality_counts)
    
    return df

def eco_score(text: str) -> int:
    """Count eco-friendly keyword occurrences."""
    if not isinstance(text, str):
        return 0
    text_lower = text.lower()
    return sum(text_lower.count(keyword) for keyword in ECO_KEYWORDS)

def calculate_eco_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate eco-friendliness scores from text fields."""
    df['combined_text'] = (
        df['hotel_description'].fillna('') + ' ' +
        df['hotel_facilities'].fillna('') + ' ' +
        df['room_facilities'].fillna('') + ' ' +
        df['additional_info'].fillna('') + ' ' +
        df['point_of_interest'].fillna('')
    )
    
    df['eco_score'] = df['combined_text'].apply(eco_score)
    
    max_score = df['eco_score'].max()
    if max_score > 0:
        df['eco_norm'] = df['eco_score'] / max_score
    else:
        df['eco_norm'] = 0
    
    return df

def calculate_sustainability_score(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate comprehensive sustainability score."""
    scaler = MinMaxScaler()
    df['city_density_norm'] = scaler.fit_transform(df[['city_density']])
    df['locality_density_norm'] = scaler.fit_transform(df[['locality_density']])
    
    if df['site_review_rating'].max() > 0:
        df['rating_norm'] = scaler.fit_transform(df[['site_review_rating']])
    else:
        df['rating_norm'] = 0
    
    if 'guest_recommendation' in df.columns and df['guest_recommendation'].max() > 0:
        df['guest_recommendation_norm'] = df['guest_recommendation'] / 100.0
    else:
        df['guest_recommendation_norm'] = df['rating_norm']
    
    df['sustainability_score'] = (
        ALPHA_DENSITY * (1 - df['city_density_norm']) +
        BETA_ECO * df['eco_norm'] +
        GAMMA_RATING * df['rating_norm']
    )
    
    return df

def build_feature_matrix(df: pd.DataFrame):
    """Build combined feature matrix."""
    numeric_features = [
        'hotel_star_rating',
        'site_review_rating',
        'site_review_count',
        'guest_recommendation',
        'city_density',
        'locality_density',
        'sustainability_score'
    ]
    
    df_features = df[['combined_text'] + numeric_features].copy()
    
    pipeline = Pipeline([
        ('features', ColumnTransformer([
            ('text', TfidfVectorizer(
                max_features=8000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2
            ), 'combined_text'),
            ('numeric', StandardScaler(), numeric_features)
        ]))
    ])
    
    hotel_matrix = pipeline.fit_transform(df_features)
    
    return hotel_matrix, pipeline

def recommend_similar_hotels(
    df: pd.DataFrame,
    hotel_id: str,
    pipeline,
    hotel_matrix,
    top_k: int = 10,
    alpha: float = 0.7,
    beta: float = 0.3
) -> pd.DataFrame:
    """Recommend hotels similar to a given hotel."""
    hotel_idx = df[df['property_id'] == hotel_id].index
    
    if len(hotel_idx) == 0:
        return pd.DataFrame()
    
    hotel_idx = hotel_idx[0]
    hotel_vector = hotel_matrix[hotel_idx]
    
    similarities = cosine_similarity(hotel_vector, hotel_matrix).flatten()
    sustainability_scores = df['sustainability_score'].values
    
    final_scores = alpha * similarities + beta * sustainability_scores
    
    top_indices = np.argsort(final_scores)[::-1]
    top_indices = [idx for idx in top_indices if idx != hotel_idx][:top_k]
    
    recommendations = df.iloc[top_indices][[
        'property_id', 'property_name', 'city', 'state', 'country',
        'hotel_star_rating', 'site_review_rating', 'site_review_count',
        'sustainability_score', 'eco_score'
    ]].copy()
    
    recommendations['similarity'] = similarities[top_indices]
    recommendations['final_score'] = final_scores[top_indices]
    
    recommendations = recommendations.sort_values('final_score', ascending=False)
    
    return recommendations

def recommend_from_preferences(
    df: pd.DataFrame,
    pipeline,
    hotel_matrix,
    preferred_city: str = None,
    min_rating: float = 0.0,
    min_star_rating: float = 0.0,
    sustainability_priority: float = 0.5,
    top_k: int = 10
) -> pd.DataFrame:
    """
    Recommend hotels based on user preferences (no specific seed hotel).
    
    Args:
        df: DataFrame with hotel data
        pipeline: Fitted feature pipeline
        hotel_matrix: Computed feature matrix
        preferred_city: Filter by city (None for any)
        min_rating: Minimum site review rating
        min_star_rating: Minimum hotel star rating
        sustainability_priority: 0-1, weight for sustainability (default 0.5)
        top_k: Number of recommendations
        
    Returns:
        DataFrame with top k recommendations
    """
    # Filter hotels by preferences
    mask = (df['site_review_rating'] >= min_rating) & \
           (df['hotel_star_rating'] >= min_star_rating)
    
    if preferred_city:
        mask &= (df['city'].str.lower() == preferred_city.lower())
    
    filtered_df = df[mask]
    
    if len(filtered_df) == 0:
        print("No hotels match the given criteria")
        return pd.DataFrame()
    
    # Get indices of filtered hotels
    filtered_indices = filtered_df.index.tolist()
    
    # Create user preference vector (average of filtered hotels)
    filtered_matrix = hotel_matrix[filtered_indices]
    user_vector = filtered_matrix.mean(axis=0)
    
    # FIX: Convert sparse matrix to array if needed
    if hasattr(user_vector, 'A1'):
        user_vector = user_vector.A1  # Convert sparse matrix to 1D array
    user_vector = np.asarray(user_vector).reshape(1, -1)
    
    # Compute similarity of all hotels to user vector
    similarities = cosine_similarity(user_vector, hotel_matrix).flatten()
    
    # Get sustainability scores
    sustainability_scores = df['sustainability_score'].values
    
    # Compute final scores
    alpha = 1 - sustainability_priority
    beta = sustainability_priority
    final_scores = alpha * similarities + beta * sustainability_scores
    
    # Get top k indices
    top_indices = np.argsort(final_scores)[::-1][:top_k]
    
    # Build recommendation dataframe
    recommendations = df.iloc[top_indices][[
        'property_id', 'property_name', 'city', 'state', 'country',
        'hotel_star_rating', 'site_review_rating', 'site_review_count',
        'sustainability_score', 'eco_score'
    ]].copy()
    
    recommendations['similarity'] = similarities[top_indices]
    recommendations['final_score'] = final_scores[top_indices]
    
    # Sort by final score
    recommendations = recommendations.sort_values('final_score', ascending=False)
    
    return recommendations

# ============================================================================
# DATA LOADING WITH CACHING
# ============================================================================

@st.cache_data
def load_data():
    """Load and prepare data (cached)."""
    df = load_and_clean_data('goibibo_com-travel_sample.csv')
    df = calculate_density_features(df)
    df = calculate_eco_features(df)
    df = calculate_sustainability_score(df)
    return df

@st.cache_resource
def load_model(_df):
    """Build feature matrix and pipeline (cached)."""
    hotel_matrix, pipeline = build_feature_matrix(_df)
    return hotel_matrix, pipeline

# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    """Main Streamlit app."""
    
    # Header
    st.title("🏨 Sustainable Hotel Recommendation System")
    st.markdown("""
    ### Find eco-friendly hotels while avoiding over-touristed destinations
    
    This system uses AI to recommend hotels based on:
    - **Content similarity**: Hotels matching your preferences
    - **Sustainability**: Eco-friendly features and avoiding crowded areas
    - **Quality**: Guest ratings and reviews
    
    ---
    """)
    
    # Load data
    try:
        with st.spinner("Loading hotel data..."):
            df = load_data()
            hotel_matrix, pipeline = load_model(df)
        
        st.success(f"✅ Loaded {len(df):,} hotels")
        
    except FileNotFoundError:
        st.error("❌ Error: hotels.csv not found. Please place the file in the same directory as this app.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading data: {str(e)}")
        st.stop()
    
    # Mode selection
    mode = st.radio(
        "Choose recommendation mode:",
        ["🔍 Find hotels similar to one I like", "✨ Recommend based on my preferences"],
        horizontal=True
    )
    
    st.markdown("---")
    
    # Mode 1: Similar hotels
    if mode == "🔍 Find hotels similar to one I like":
        st.subheader("Find Similar Hotels")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create hotel selection mapping
            hotel_options = df[['property_id', 'property_name', 'city']].copy()
            hotel_options['display'] = hotel_options['property_name'] + " (" + hotel_options['city'] + ")"
            
            selected_display = st.selectbox(
                "Select a hotel:",
                options=hotel_options['display'].tolist(),
                index=0
            )
            
            selected_hotel_id = hotel_options[hotel_options['display'] == selected_display]['property_id'].iloc[0]
        
        with col2:
            sustainability_weight = st.slider(
                "Sustainability Priority",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.1,
                help="0 = Focus on similarity only, 1 = Focus on sustainability only"
            )
        
        num_results = st.slider("Number of recommendations", 5, 20, 10)
        
        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Finding similar hotels..."):
                alpha = 1 - sustainability_weight
                beta = sustainability_weight
                
                recommendations = recommend_similar_hotels(
                    df, selected_hotel_id, pipeline, hotel_matrix,
                    top_k=num_results, alpha=alpha, beta=beta
                )
                
                if recommendations.empty:
                    st.warning("No recommendations found.")
                else:
                    st.success(f"Found {len(recommendations)} recommendations!")
                    
                    # Display results
                    for idx, row in recommendations.iterrows():
                        with st.container():
                            col1, col2, col3 = st.columns([3, 1, 1])
                            
                            with col1:
                                st.markdown(f"**{row['property_name']}**")
                                st.caption(f"📍 {row['city']}, {row['state']}, {row['country']}")
                                
                                # Eco badge
                                if row['eco_score'] > 0:
                                    st.markdown("🌿 **Eco-friendly**")
                            
                            with col2:
                                st.metric("⭐ Rating", f"{row['site_review_rating']:.1f}")
                                st.caption(f"{'⭐' * int(row['hotel_star_rating'])} hotel")
                            
                            with col3:
                                st.metric("🌍 Sustainability", f"{row['sustainability_score']:.2f}")
                                st.caption(f"Score: {row['final_score']:.3f}")
                            
                            st.divider()
    
    # Mode 2: Preference-based
    else:
        st.subheader("Recommend Based on Preferences")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            cities = ["Any"] + sorted(df['city'].unique().tolist())
            preferred_city = st.selectbox("Preferred City", cities)
        
        with col2:
            min_rating = st.slider(
                "Minimum Rating",
                min_value=0.0,
                max_value=5.0,
                value=3.5,
                step=0.5
            )
        
        with col3:
            min_stars = st.slider(
                "Minimum Star Rating",
                min_value=0.0,
                max_value=5.0,
                value=3.0,
                step=0.5
            )
        
        col1, col2 = st.columns(2)
        
        with col1:
            sustainability_priority = st.slider(
                "Sustainability Priority",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.1,
                help="Higher values prioritize eco-friendly and less crowded hotels"
            )
        
        with col2:
            num_results = st.slider("Number of recommendations", 5, 20, 10)
        
        if st.button("Get Recommendations", type="primary"):
            with st.spinner("Finding best hotels for you..."):
                recommendations = recommend_from_preferences(
                    df, pipeline, hotel_matrix,
                    preferred_city=preferred_city if preferred_city != "Any" else None,
                    min_rating=min_rating,
                    min_star_rating=min_stars,
                    sustainability_priority=sustainability_priority,
                    top_k=num_results
                )
                
                if recommendations.empty:
                    st.warning("No hotels match your criteria. Try adjusting your filters.")
                else:
                    st.success(f"Found {len(recommendations)} recommendations!")
                    
                    # Display results
                    for idx, row in recommendations.iterrows():
                        with st.container():
                            col1, col2, col3 = st.columns([3, 1, 1])
                            
                            with col1:
                                st.markdown(f"**{row['property_name']}**")
                                st.caption(f"📍 {row['city']}, {row['state']}, {row['country']}")
                                
                                # Eco badge
                                if row['eco_score'] > 0:
                                    st.markdown("🌿 **Eco-friendly**")
                            
                            with col2:
                                st.metric("⭐ Rating", f"{row['site_review_rating']:.1f}")
                                st.caption(f"{'⭐' * int(row['hotel_star_rating'])} hotel")
                            
                            with col3:
                                st.metric("🌍 Sustainability", f"{row['sustainability_score']:.2f}")
                                st.caption(f"Score: {row['final_score']:.3f}")
                            
                            st.divider()
    
    # Footer
    st.markdown("---")
    st.caption("💡 Sustainability score combines low tourist density, eco-friendly features, and quality ratings.")

if __name__ == "__main__":
    main()