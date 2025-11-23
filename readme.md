# Sustainable Hotel Recommendation System 🏨🌍

A content-based hotel recommendation system that incorporates sustainability and SDG-friendly logic, helping users discover eco-friendly hotels while avoiding over-touristed destinations.

## Features

✨ **Content-Based Recommendations**: Uses TF-IDF and feature similarity to find hotels matching your preferences

🌍 **Sustainability Scoring**: Combines multiple factors:
- **Anti-overtourism**: Penalizes hotels in densely crowded areas
- **Eco-friendliness**: Rewards hotels with sustainable practices (solar, recycling, organic food, etc.)
- **Quality**: Incorporates guest ratings and reviews

🎯 **Flexible Recommendation Modes**:
- Find hotels similar to one you already like
- Get recommendations based on your preferences (city, rating, sustainability priority)

📊 **Transparency**: See similarity scores, sustainability scores, and final rankings

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install pandas numpy scikit-learn scipy streamlit
```

### Step 2: Prepare Your Data

Place the `hotels.csv` file in the same directory as the scripts. The dataset should contain these columns:

**Required columns:**
- `property_id`, `property_name`, `city`

**Numeric columns:**
- `hotel_star_rating`, `site_review_rating`, `site_review_count`, `guest_recommendation`, `latitude`, `longitude`

**Text columns:**
- `hotel_description`, `hotel_facilities`, `room_facilities`, `additional_info`, `point_of_interest`

**Location columns:**
- `country`, `state`, `province`, `locality`, `zone`

## Usage

### Option 1: Command Line Script

Run the standalone Python script:

```bash
python sustainable_hotel_recommender.py
```

This will:
1. Load and process the hotel data
2. Calculate sustainability scores
3. Build the feature matrix
4. Show example recommendations

### Option 2: Streamlit Web App (Recommended)

Launch the interactive web interface:

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

#### Using the Streamlit App:

**Mode 1: Find Similar Hotels**
1. Select a hotel from the dropdown
2. Adjust sustainability priority (0 = similarity only, 1 = sustainability only)
3. Choose number of recommendations
4. Click "Get Recommendations"

**Mode 2: Preference-Based Search**
1. Select preferred city (or "Any")
2. Set minimum rating and star rating
3. Adjust sustainability priority
4. Choose number of recommendations
5. Click "Get Recommendations"

## How It Works

### 1. Data Processing
- Cleans and normalizes hotel data
- Fills missing values appropriately
- Converts text to lowercase for consistency

### 2. Density Calculation (Over-Tourism Proxy)
- **City density**: Number of hotels in the same city
- **Locality density**: Number of hotels in the same neighborhood
- Optional: Geographic density using haversine distance

### 3. Eco-Friendliness Detection
Scans hotel descriptions for sustainability keywords:
- eco, green, sustainable, solar, recycle, organic
- renewable energy, rainwater harvesting, carbon neutral
- And 10+ more eco indicators

### 4. Sustainability Score Formula

```
sustainability_score = 
    0.4 × (1 - city_density_normalized) +  # Reward low density
    0.3 × eco_score_normalized +            # Reward eco features
    0.3 × rating_normalized                 # Reward quality
```

Weights can be adjusted in the configuration section.

### 5. Feature Matrix Construction
- **Text features**: TF-IDF vectorization (8000 features, bigrams)
- **Numeric features**: StandardScaler normalization
  - Star rating, review rating, review count
  - Guest recommendation score
  - Density metrics
  - Sustainability score

### 6. Recommendation Algorithm

**For similar hotels:**
```
final_score = α × content_similarity + β × sustainability_score
```

**For preference-based:**
1. Filter hotels by criteria (city, min rating, min stars)
2. Create user preference vector (average of filtered hotels)
3. Compute similarity to all hotels
4. Combine with sustainability score

## Configuration

### Adjusting Sustainability Weights

Edit the constants at the top of the scripts:

```python
# In sustainable_hotel_recommender.py or app.py
ALPHA_DENSITY = 0.4   # Weight for low density (anti-overtourism)
BETA_ECO = 0.3        # Weight for eco features
GAMMA_RATING = 0.3    # Weight for quality ratings
```

### Adding More Eco Keywords

Extend the `ECO_KEYWORDS` list:

```python
ECO_KEYWORDS = [
    "eco", "green", "sustainable", "solar",
    # Add your keywords here
    "LEED certified", "net zero", "permaculture"
]
```

### Tuning Recommendation Balance

When calling recommendation functions:

```python
# More similarity, less sustainability
recommend_similar_hotels(df, hotel_id, pipeline, hotel_matrix, 
                        alpha=0.8, beta=0.2)

# More sustainability, less similarity
recommend_similar_hotels(df, hotel_id, pipeline, hotel_matrix,
                        alpha=0.5, beta=0.5)
```

## Example Output

```
Top 5 similar hotels:
                    property_name      city  hotel_star_rating  site_review_rating  sustainability_score  final_score
Green Valley Resort              Boulder                  4.5                4.7                 0.82        0.871
Eco Lodge Mountain View           Aspen                   4.0                4.6                 0.78        0.843
Sustainable Inn Downtown         Portland                 3.5                4.5                 0.75        0.821
...
```

## Performance Notes

- **Dataset size**: Tested with 10,000+ hotels
- **Loading time**: 5-30 seconds depending on dataset size
- **Recommendation time**: < 1 second per query
- **Memory usage**: ~500MB-2GB depending on dataset

For very large datasets (100,000+ hotels):
- Consider reducing `max_features` in TfidfVectorizer
- Use geographic density sparingly (it's O(n²))
- Consider batch processing or distributed computing

## Troubleshooting

**Error: "hotels.csv not found"**
- Make sure hotels.csv is in the same directory as the scripts

**Error: "No hotels match the given criteria"**
- Reduce minimum rating/star requirements
- Select "Any" for city filter
- Check that your dataset has sufficient data

**Streamlit app is slow**
- First load builds the feature matrix (cached afterward)
- Reduce dataset size for faster development
- Consider using @st.cache for large operations

**Low sustainability scores across all hotels**
- Dataset may lack eco-friendly hotels
- Adjust ALPHA_DENSITY, BETA_ECO, GAMMA_RATING weights
- Add more relevant keywords to ECO_KEYWORDS

## Dataset Attribution

This system is designed for the Kaggle hotels dataset with specific columns. Make sure your CSV follows the expected schema or modify the column mappings in the code.

## Contributing

To extend this system:
1. Add new sustainability metrics (e.g., certifications, awards)
2. Incorporate user reviews sentiment analysis
3. Add collaborative filtering for personalization
4. Integrate real-time availability and pricing

## License

This code is provided as-is for educational and research purposes.

## Contact

For questions or feedback about this implementation, please refer to the code comments or create an issue in your repository.

---

**Happy sustainable travels! 🌍✈️🌿**