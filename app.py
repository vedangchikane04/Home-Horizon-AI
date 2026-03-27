import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Page configuration
st.set_page_config(
    page_title="Home Horizon AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    /* Ink Wash Theme - Dark with blue-green tones */
    .main-header {
        font-size: 2.5rem;
        color: #00D4AA;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 0 10px rgba(0, 212, 170, 0.3);
    }
    .sub-header {
        font-size: 1.8rem;
        color: #80E6FF;
        margin-top: 2rem;
        border-bottom: 2px solid #00D4AA;
        padding-bottom: 0.5rem;
    }
    
    /* Prediction cards - Ink wash style */
    .prediction-card {
        background: linear-gradient(135deg, rgba(0, 20, 40, 0.9) 0%, rgba(0, 40, 60, 0.9) 100%);
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #00D4AA;
        box-shadow: 0 4px 20px rgba(0, 212, 170, 0.2);
    }
    
    /* Good/Bad investment styles */
    .good-investment {
        color: #00FFAA;
        font-weight: bold;
        font-size: 1.2rem;
        text-shadow: 0 0 8px rgba(0, 255, 170, 0.5);
    }
    .bad-investment {
        color: #FF5588;
        font-weight: bold;
        font-size: 1.2rem;
        text-shadow: 0 0 8px rgba(255, 85, 136, 0.5);
    }
    
    /* Button styling */
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #0066CC 0%, #00AACC 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        background: linear-gradient(135deg, #00AACC 0%, #00CCAA 100%);
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 212, 170, 0.4);
    }
    
    /* Metrics and numbers */
    .stMetric {
        background: rgba(0, 40, 60, 0.7);
        border-radius: 8px;
        padding: 10px;
        border: 1px solid rgba(0, 212, 170, 0.3);
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0A1929 0%, #1A2B3A 100%);
    }
    
    /* Input fields */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background: rgba(10, 25, 41, 0.8);
        border: 1px solid #00D4AA;
        color: #80E6FF;
        border-radius: 6px;
    }
    
    /* Slider styling */
    .stSlider {
        color: #00D4AA;
    }
    
    /* Radio buttons */
    .stRadio > div {
        background: rgba(10, 25, 41, 0.8);
        padding: 10px;
        border-radius: 8px;
        border: 1px solid rgba(0, 212, 170, 0.3);
    }
    
    /* Dataframe styling */
    .stDataFrame {
        background: rgba(10, 25, 41, 0.8);
        border: 1px solid #00D4AA;
        border-radius: 8px;
    }
    
    /* Success/Warning/Info boxes */
    .stAlert {
        background: rgba(10, 25, 41, 0.9);
        border: 1px solid;
        border-radius: 8px;
    }
    .stAlert [data-testid="stMarkdownContainer"] {
        color: #80E6FF;
    }
    
    /* Divider lines */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, #00D4AA, transparent);
        margin: 2rem 0;
    }
    
    /* Card hover effects */
    div[data-testid="column"] {
        transition: transform 0.3s ease;
    }
    div[data-testid="column"]:hover {
        transform: translateY(-5px);
    }
    
    /* Background effect for main content */
    .main .block-container {
        background: linear-gradient(135deg, #0A1929 0%, #0F2D44 100%);
        padding-top: 2rem;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(10, 25, 41, 0.8);
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #00D4AA, #0066CC);
        border-radius: 5px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #00FFAA, #00AACC);
    }
    </style>
""", unsafe_allow_html=True)

# Load models with better error handling
@st.cache_resource
def load_models():
    """Load pre-trained models"""
    models_loaded = False
    clf_model = None
    reg_model = None
    feature_columns = []
    label_encoders = {}
    
    try:
        # Load feature columns
        if os.path.exists('models/feature_columns.pkl'):
            with open('models/feature_columns.pkl', 'rb') as f:
                feature_columns = pickle.load(f)
        
        # Load classification model
        if os.path.exists('models/best_classification_model.pkl'):
            with open('models/best_classification_model.pkl', 'rb') as f:
                clf_model = pickle.load(f)
        
        # Load regression model
        if os.path.exists('models/best_regression_model.pkl'):
            with open('models/best_regression_model.pkl', 'rb') as f:
                reg_model = pickle.load(f)
        
        # Load label encoders if they exist
        if os.path.exists('models/label_encoders.pkl'):
            with open('models/label_encoders.pkl', 'rb') as f:
                label_encoders = pickle.load(f)
        
        models_loaded = clf_model is not None and reg_model is not None
        
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        models_loaded = False
    
    return clf_model, reg_model, feature_columns, label_encoders, models_loaded

# Load sample data for visualization
@st.cache_data
def load_sample_data():
    """Load sample data for visualizations"""
    try:
        # Try multiple possible locations
        possible_paths = [
            'data/processed/engineered_data.csv',
            'data/processed/processed_data.csv',
            'data/processed/simple_processed_data.csv'
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                # Ensure we have the required columns
                required_cols = ['Price_in_Lakhs', 'Good_Investment']
                if all(col in df.columns for col in required_cols):
                    return df
        
        # If no file found, create sample data
        st.warning("No processed data found. Using sample data.")
        return create_sample_data()
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return create_sample_data()

def create_sample_data():
    """Create sample data for demonstration"""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'City': np.random.choice(['Chennai', 'Mumbai', 'Bangalore', 'Delhi', 'Hyderabad'], n_samples),
        'Price_in_Lakhs': np.random.uniform(50, 500, n_samples),
        'Size_in_SqFt': np.random.randint(500, 5000, n_samples),
        'BHK': np.random.choice([1, 2, 3, 4], n_samples),
        'Good_Investment': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
        'Future_Price_5Y': np.random.uniform(75, 750, n_samples),
        'Price_per_SqFt': np.random.uniform(1000, 15000, n_samples)
    }
    
    return pd.DataFrame(data)

def prepare_input_for_prediction(input_dict, feature_columns, label_encoders):
    """Prepare input data for prediction"""
    # Create a DataFrame from input
    input_df = pd.DataFrame([input_dict])
    
    # Apply label encoding if encoders exist
    for col, encoder in label_encoders.items():
        if col in input_df.columns:
            # Fill missing with 'Unknown' and encode
            input_df[col] = input_df[col].fillna('Unknown').astype(str)
            try:
                # Transform using the encoder
                input_df[col] = encoder.transform(input_df[col])
            except:
                # If value not seen during training, use -1
                input_df[col] = -1
    
    # Ensure all required feature columns exist
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    # Keep only the columns that were used during training
    input_df = input_df[feature_columns]
    
    # Convert to float
    input_df = input_df.astype(float)
    
    return input_df

def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 Home Horizon AI</h1>', unsafe_allow_html=True)
    st.markdown("### Predict Property Profitability & Future Value")
    
    # Load models and data
    clf_model, reg_model, feature_columns, label_encoders, models_loaded = load_models()
    df = load_sample_data()
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3067/3067256.png", width=100)
        st.title("Navigation")
        
        page = st.radio(
            "Choose a page:",
            ["📊 Predict Investment", "🔍 Property Search", "📋 Model Performance"]
        )
        
        st.markdown("---")

    
    if page == "📊 Predict Investment":
        render_prediction_page(clf_model, reg_model, feature_columns, label_encoders, models_loaded)
    elif page == "🔍 Property Search":
        render_search_page(df)
    elif page == "📋 Model Performance":
        render_performance_page()

def render_prediction_page(clf_model, reg_model, feature_columns, label_encoders, models_loaded):
    st.markdown('<h2 class="sub-header">Property Investment Prediction</h2>', unsafe_allow_html=True)
    
    # Create two columns for input form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Property Details")
        
        # Basic information
        city = st.selectbox("City", ["Chennai", "Pune", "Mumbai", "Bangalore", "Delhi", "Hyderabad"])
        locality = st.text_input("Locality", "Anna Nagar")
        property_type = st.selectbox("Property Type", ["Apartment", "Independent House", "Villa"])
        bhk = st.slider("BHK", 1, 5, 2)
        
        # Size and price
        size_sqft = st.number_input("Size (Sq Ft)", min_value=300, max_value=5000, value=1200, step=50)
        price_lakhs = st.number_input("Current Price (Lakhs ₹)", min_value=10, max_value=500, value=75, step=5)
        
        # Calculate price per sq ft
        if size_sqft > 0:
            price_per_sqft = (price_lakhs * 100000) / size_sqft
            st.metric("Price per Sq Ft", f"₹{price_per_sqft:,.0f}")
    
    with col2:
        st.subheader("Additional Features")
        
        # Property features
        year_built = st.slider("Year Built", 1950, 2024, 2015)
        age_of_property = 2024 - year_built
        furnished_status = st.selectbox("Furnished Status", ["Unfurnished", "Semi-Furnished", "Furnished"])
        
        # Location features
        floor_no = st.number_input("Floor Number", 0, 50, 3)
        total_floors = st.number_input("Total Floors", 1, 50, 10)
        
        # Amenities and facilities
        nearby_schools = st.slider("Nearby Schools (Rating)", 1, 10, 7)
        nearby_hospitals = st.slider("Nearby Hospitals (Rating)", 1, 10, 6)
        transport_access = st.select_slider("Transport Accessibility", options=["Low", "Medium", "High"], value="High")
        
        # Additional
        parking = st.selectbox("Parking Available", ["No", "Yes"])
        security = st.selectbox("Security", ["No", "Yes"])
        amenities_count = st.slider("Number of Amenities", 0, 10, 3)
        facing = st.selectbox("Facing Direction", ["North", "South", "East", "West"])
    
    # Prediction button
    if st.button("🔮 Analyze Investment Potential", type="primary", use_container_width=True):
        if not models_loaded:
            st.warning("⚠️ Using demonstration mode. Train models for accurate predictions.")
            
            # Show demo predictions
            st.markdown("---")
            st.markdown('<h2 class="sub-header">📊 Demo Prediction Results</h2>', unsafe_allow_html=True)
            
            # Demo results
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### Investment Recommendation")
                st.markdown('<div class="prediction-card">'
                           '<h3 class="good-investment">✓ GOOD INVESTMENT</h3>'
                           '<p>Confidence: 85% (Demo)</p>'
                           '</div>', unsafe_allow_html=True)
            
            with col2:
                future_price = price_lakhs * 1.5  # 50% increase for demo
                st.markdown("### Price Forecast")
                st.markdown(f'<div class="prediction-card">'
                           f'<h3>Estimated Value in 5 Years:</h3>'
                           f'<h2>₹{future_price:,.2f} Lakhs</h2>'
                           f'<p>Current Price: ₹{price_lakhs:,.2f} Lakhs</p>'
                           f'<p>Expected Appreciation: 50% (Demo)</p>'
                           '</div>', unsafe_allow_html=True)
            
        else:
            # Prepare input data
            input_dict = {
                'City': city,
                'Locality': locality,
                'Property_Type': property_type,
                'BHK': bhk,
                'Size_in_SqFt': size_sqft,
                'Price_in_Lakhs': price_lakhs,
                'Price_per_SqFt': (price_lakhs * 100000) / size_sqft if size_sqft > 0 else 0,
                'Year_Built': year_built,
                'Furnished_Status': furnished_status,
                'Floor_No': floor_no,
                'Total_Floors': total_floors,
                'Age_of_Property': age_of_property,
                'Nearby_Schools': nearby_schools,
                'Nearby_Hospitals': nearby_hospitals,
                'Public_Transport_Accessibility': transport_access,
                'Parking_Space': 1 if parking == "Yes" else 0,
                'Security': 1 if security == "Yes" else 0,
                'Amenities_Count': amenities_count,
                'Facing': facing
            }
            
            try:
                # Prepare input for prediction
                input_data = prepare_input_for_prediction(input_dict, feature_columns, label_encoders)
                
                # Make predictions
                investment_pred = clf_model.predict(input_data)[0]
                investment_proba = clf_model.predict_proba(input_data)[0]
                future_price_pred = reg_model.predict(input_data)[0]
                
                # Display results
                st.markdown("---")
                st.markdown('<h2 class="sub-header">📊 Prediction Results</h2>', unsafe_allow_html=True)
                
                # Create columns for results
                res_col1, res_col2 = st.columns(2)
                
                with res_col1:
                    st.markdown("### Investment Recommendation")
                    if investment_pred == 1:
                        st.markdown('<div class="prediction-card">'
                                   '<h3 class="good-investment">✓ GOOD INVESTMENT</h3>'
                                   f'<p>Confidence: {investment_proba[1]*100:.1f}%</p>'
                                   '</div>', unsafe_allow_html=True)
                        st.success("This property shows strong investment potential!")
                    else:
                        st.markdown('<div class="prediction-card">'
                                   '<h3 class="bad-investment">✗ NOT RECOMMENDED</h3>'
                                   f'<p>Confidence: {investment_proba[0]*100:.1f}%</p>'
                                   '</div>', unsafe_allow_html=True)
                        st.warning("Consider other properties with better investment metrics.")
                
                with res_col2:
                    st.markdown("### Price Forecast")
                    st.markdown(f'<div class="prediction-card">'
                               f'<h3>Estimated Value in 5 Years:</h3>'
                               f'<h2>₹{future_price_pred:,.2f} Lakhs</h2>'
                               f'<p>Current Price: ₹{price_lakhs:,.2f} Lakhs</p>'
                               f'<p>Expected Appreciation: {((future_price_pred/price_lakhs)-1)*100:.1f}%</p>'
                               '</div>', unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")
                st.info("Try training the models with more data or check the input features.")

def render_search_page(df):
    st.markdown('<h2 class="sub-header">🔍 Property Search & Filter</h2>', unsafe_allow_html=True)
    
    if df is not None and len(df) > 0:
        # Filters
        col1, col2 = st.columns(2)
        with col1:
            if 'City' in df.columns:
                selected_city = st.multiselect("Select Cities", df['City'].unique(), 
                                             default=df['City'].unique()[:min(3, len(df['City'].unique()))])
            min_price = st.number_input("Min Price (Lakhs ₹)", 
                                       value=float(df['Price_in_Lakhs'].min()),
                                       min_value=0.0)
        with col2:
            if 'BHK' in df.columns:
                bhk_filter = st.multiselect("BHK", sorted(df['BHK'].unique()), 
                                          default=[2, 3] if 2 in df['BHK'].unique() and 3 in df['BHK'].unique() else [])
            max_price = st.number_input("Max Price (Lakhs ₹)", 
                                       value=float(df['Price_in_Lakhs'].max()),
                                       min_value=0.0)
        
        # Apply filters
        filtered_df = df.copy()
        
        if 'City' in df.columns and selected_city:
            filtered_df = filtered_df[filtered_df['City'].isin(selected_city)]
        
        filtered_df = filtered_df[(filtered_df['Price_in_Lakhs'] >= min_price) & 
                                 (filtered_df['Price_in_Lakhs'] <= max_price)]
        
        if 'BHK' in df.columns and bhk_filter:
            filtered_df = filtered_df[filtered_df['BHK'].isin(bhk_filter)]
        
        # Display results
        st.markdown(f"**Found {len(filtered_df)} properties**")
        
        if len(filtered_df) > 0:
            # Show data table
            display_cols = ['City', 'Price_in_Lakhs', 'Size_in_SqFt', 'BHK', 'Good_Investment']
            display_cols = [col for col in display_cols if col in filtered_df.columns]
            
            st.dataframe(
                filtered_df[display_cols].head(20),
                use_container_width=True
            )
            
            # Download button
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Data",
                data=csv,
                file_name="filtered_properties.csv",
                mime="text/csv"
            )
        else:
            st.info("No properties match your filters.")
    else:
        st.warning("No data available for search. Please process data first.")

def render_performance_page():
    st.markdown('<h2 class="sub-header">📋 Model Performance & MLflow Tracking</h2>', unsafe_allow_html=True)
    
    # Check if MLflow runs exist
    if os.path.exists('mlruns'):
        st.success("✅ MLflow tracking is enabled.")
        
        # Try to load performance metrics
        try:
            if os.path.exists('reports/classification_metrics.csv'):
                clf_metrics = pd.read_csv('reports/classification_metrics.csv')
                st.subheader("Classification Model Performance")
                st.dataframe(clf_metrics)
            
            if os.path.exists('reports/regression_metrics.csv'):
                reg_metrics = pd.read_csv('reports/regression_metrics.csv')
                st.subheader("Regression Model Performance")
                st.dataframe(reg_metrics)
                
        except:
            pass
        
    else:
        st.warning("MLflow runs not found. Train models to see performance metrics.")
    
    # Display MLflow UI link
    st.markdown("""
    **Access MLflow UI:**
    1. Open terminal in project directory
    2. Run: `mlflow ui --backend-store-uri sqlite:///mlruns.db`
    3. Open browser to: http://localhost:5000
    """)
    
    # Model retraining option
    st.markdown("---")
    st.subheader("Retrain Models")
    
    if st.button("🔄 Retrain Models with Current Data", type="secondary"):
        st.info("""
        To retrain models:
        1. Run: `python run_pipeline.py`
        2. Wait for training to complete
        3. Refresh this page
        """)

if __name__ == "__main__":
    main()