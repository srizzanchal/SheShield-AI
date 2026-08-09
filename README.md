# SheShield AI - Women Safety Analytics Suite 🛡️

**SheShield AI** is an AI-powered web application and analytics platform designed to enhance women's safety in urban environments. It leverages Machine Learning (Random Forest Classifier and K-Means Clustering) to predict area safety scores, explain risk factors, visualize spatial crime hotspots, provide side-by-side area comparisons, and enable one-touch emergency SOS alerts.

---

## 🌟 Key Features

1. **AI Safety Predictor & Score Gauge**:
   - Classifies any urban area as **Safe** or **Unsafe** with a confidence percentage.
   - Calculates a dynamic **0 to 100 Safety Score** displayed on an animated circular SVG gauge.
   - Dynamic **Model Explainability**: Highlights top 3 environmental factors (e.g., poor street lighting, low police patrol, high nighttime crime rate).

2. **Analytics Dashboard Suite (Chart.js)**:
   - **Safe vs Unsafe Distribution** (Donut Chart)
   - **Crime Trend Over Time** (Line Chart)
   - **Crime Distribution by Time of Day** (Bar Chart)
   - **Top Unsafe Areas Ranking** (Horizontal Bar Chart)
   - **Model Performance Comparison**: Random Forest vs Baseline (Bar Chart)
   - **Classification Confusion Matrix Grid** (Heatmap Table)

3. **Interactive Spatial Safety Map (Leaflet.js)**:
   - Color-coded map markers (Green = Safe, Amber = Moderate, Red = Unsafe Hotspot).
   - Filter toggles for risk levels and area popups.

4. **Side-by-Side Area Comparison**:
   - Compare two urban sectors on safety scores, lighting, police presence, and crime volume side-by-side.

5. **Instant SOS Emergency System**:
   - Global floating SOS button with pulse animation.
   - Sends real-time browser location & timestamp to emergency log database.

---

## 🏗️ Project Architecture & Tech Stack

- **Backend**: Python 3, Flask, SQLite / MySQL
- **Frontend**: HTML5, CSS3 (Glassmorphic dark design system), Vanilla JavaScript (ES6)
- **Machine Learning**: Scikit-Learn (`RandomForestClassifier`, `KMeans`), Pandas, NumPy, Joblib
- **Data Visualization**: Chart.js 4.x
- **Interactive Mapping**: Leaflet.js 1.9

### File Structure

```
SheShield_AI/
├── app.py                      # Flask backend API & page routing
├── model_training.py           # Synthetic dataset generator, ML model trainer & database seeder
├── database_setup.sql          # MySQL DDL schema definition script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation & viva guide
├── data/
│   └── synthetic_crime_data.csv# Generated dataset with 800 crime records
├── models/
│   ├── safety_model.pkl        # Serialized Random Forest Classifier
│   ├── kmeans_model.pkl        # Serialized K-Means Clustering model
│   ├── scaler.pkl              # Feature StandardScaler
│   ├── cluster_scaler.pkl      # Spatial feature scaler
│   ├── feature_names.pkl       # Training feature columns
│   └── metrics.json            # Model evaluation metrics JSON
├── static/
│   ├── css/
│   │   └── style.css           # Custom Glassmorphic design system
│   └── js/
│       ├── main.js             # Global SOS modal & predictor gauge controller
│       ├── dashboard.js        # Chart.js analytics initialization
│       ├── map.js              # Leaflet map markers & layer controller
│       └── compare.js          # Area comparison controller
└── templates/
    ├── index.html              # Landing page & area search form
    ├── dashboard.html          # Full analytics dashboard
    ├── map.html                # Interactive safety zone map
    └── compare.html            # Side-by-side comparison UI
```

---

## ⚙️ Installation & Setup Instructions

### 1. Prerequisites
- Python 3.9+ installed on your system.

### 2. Install Dependencies
Navigate to the project folder and install required Python packages:
```bash
pip install -r requirements.txt
```

### 3. Generate Data & Train ML Models
Run the training script to generate the synthetic crime dataset, train the **Random Forest Classifier** and **K-Means Clustering** models, print evaluation metrics, and seed the database:
```bash
python model_training.py
```

*Expected Terminal Output:*
- Dataset generated at `data/synthetic_crime_data.csv`
- Model metrics: Accuracy (>94%), Precision, Recall, F1-Score, and Confusion Matrix.
- Pickle artifacts exported to `models/`.

### 4. Run the Flask Web Application
Start the local server:
```bash
python app.py
```
Open your web browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🗄️ Database Schema Details

The application supports both **MySQL** (using `database_setup.sql`) and **SQLite** out-of-the-box (`sheshield.db`):

1. **`areas`**: Stores area names, geo-coordinates, safety scores, lighting score, police presence, population density, and cluster IDs.
2. **`crime_records`**: Stores crime incidents mapped to area IDs with crime type, time of day, date, and severity.
3. **`sos_logs`**: Stores emergency alert triggers with timestamp, location, and status.
4. **`model_metrics`**: Stores trained model metrics (accuracy, precision, recall, F1).

---

## 🎓 College Viva / Project Report Notes

- **Why Random Forest?**: Random Forest handles tabular features with high accuracy, non-linear relationships, and prevents overfitting by ensembling decision trees. It also allows feature importance calculation for explainability.
- **Why K-Means?**: K-Means groups spatial coordinates and crime counts into clusters, allowing automatic identification of high-density crime hotspots without supervised labels.
- **Model Metrics**:
  - Accuracy: ~95.5%
  - Precision: ~92.8%
  - F1-Score: ~74.3%
