# 🏠 Home Horizon AI

**Home Horizon AI** is a machine learning-powered real estate investment analysis platform built with Streamlit. It predicts property profitability, forecasts future prices over 5 years, and helps users make smarter real estate investment decisions.

---

## 🚀 Features

- 🔮 **Investment Prediction** — Classifies properties as "Good Investment" or "Not Recommended" with confidence score
- 📈 **5-Year Price Forecasting** — Regression model predicts future property value
- 🔍 **Property Search & Filter** — Filter by city, BHK, and price range
- 📊 **MLflow Experiment Tracking** — Monitor model performance and retrain on demand
- 🌃 **Ink Wash Dark UI** — Premium teal/blue-green themed dark dashboard
- 📥 **Data Export** — Download filtered property data as CSV

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| ML Models | Scikit-learn (Classification + Regression) |
| Experiment Tracking | MLflow |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Serialization | Pickle |

---

## 📁 Project Structure

```
HomeHorizon_AI/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── run_pipeline.py         # Full ML training pipeline
├── data/
│   └── processed/          # Engineered & processed datasets
├── models/
│   ├── best_classification_model.pkl   # Saved classification model
│   ├── best_regression_model.pkl       # Saved regression model
│   ├── feature_columns.pkl             # Feature column names
│   └── label_encoders.pkl              # Label encoders
├── reports/
│   ├── classification_metrics.csv      # Model performance metrics
│   └── regression_metrics.csv
├── src/
│   ├── preprocessing.py                # Data cleaning & preprocessing
│   ├── feature_engineering.py          # Feature engineering logic
│   ├── train_models.py                 # Model training scripts
│   └── utils.py                        # Helper utilities
└── mlruns/                             # MLflow tracking data
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/vedangchikane04/Home-Horizon-AI.git
cd Home-Horizon-AI
```

### 2. Create & Activate Virtual Environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train Models (Optional — skip if `.pkl` files exist)
```bash
python run_pipeline.py
```

### 5. Run the App
```bash
streamlit run app.py
```

---

## 🧭 How to Use

### 📊 Predict Investment
1. Enter **property details** (city, BHK, size, price, year built, etc.)
2. Fill in **amenities & location features** (schools, hospitals, transport, etc.)
3. Click **🔮 Analyze Investment Potential**
4. View classification result + 5-year price forecast

### 🔍 Property Search
- Filter properties by **city**, **price range**, and **BHK**
- Browse filtered results and export as CSV

### 📋 Model Performance
- View classification & regression metrics from MLflow
- Launch MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlruns.db`

---

## 🏡 Property Features Used

| Feature | Description |
|---------|-------------|
| City | Chennai, Mumbai, Bangalore, Delhi, Hyderabad, Pune |
| Property Type | Apartment, Independent House, Villa |
| BHK | 1–5 bedrooms |
| Size | In square feet |
| Price | Current price in Lakhs (₹) |
| Year Built | Year of construction |
| Furnished Status | Unfurnished / Semi / Furnished |
| Nearby Schools | Rating 1–10 |
| Transport Accessibility | Low / Medium / High |
| Amenities Count | Number of amenities |

---

## 📦 Requirements

```
streamlit
pandas
numpy
scikit-learn
plotly
mlflow
pickle-mixin
```

---

## 👤 Author

**Vedang Chikane**
- GitHub: [@vedangchikane04](https://github.com/vedangchikane04)
- Email: vedangchikane@gmail.com

---

## 📄 License

This project is licensed under the MIT License.
