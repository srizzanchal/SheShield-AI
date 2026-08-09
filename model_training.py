import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import joblib
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Ensure data and models directories exist
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def generate_synthetic_data(num_samples=800):
    """
    Generate realistic synthetic dataset for Women Safety Analytics.
    Features:
    - area_name: Name of urban sector/neighborhood
    - latitude, longitude: Geo coordinates
    - crime_count: Monthly recorded crime incidents (5 to 60)
    - time_of_day: Morning, Afternoon, Evening, Night, Late Night
    - crime_type: Harassment, Theft, Stalking, Assault, Robbery
    - population_density: People per sq km (2000 to 25000)
    - lighting_score: 1 (Pitch dark) to 10 (Extremely well-lit)
    - police_presence: 1 (Negligible) to 10 (High patrol)
    - is_safe: Target label (1 = Safe, 0 = Unsafe)
    """
    np.random.seed(42)
    
    # 25 core urban area templates with realistic coordinates
    area_templates = [
        ("Central Tech Park", 28.6139, 77.2090),
        ("Green Park Sector 4", 28.5588, 77.2028),
        ("Old Industrial Area", 28.6500, 77.1500),
        ("Riverside Wholesale Market", 28.6280, 77.2450),
        ("North University Campus", 28.6900, 77.2100),
        ("South Metro Outer Ring", 28.5200, 77.2200),
        ("Cyber Hub Sector 29", 28.4900, 77.0900),
        ("West Highway Interchange", 28.6400, 77.0800),
        ("Lakeview Estates", 28.5400, 77.1800),
        ("East Commercial Strip", 28.6300, 77.2800),
        ("Old Railway Colony", 28.6600, 77.2200),
        ("Civil Lines Residential", 28.6800, 77.2300),
        ("Suburban Mall Corridor", 28.5000, 77.1000),
        ("Heritage Fort Precinct", 28.6550, 77.2400),
        ("Tech Corridor Phase 2", 28.4500, 77.0700),
        ("Warehouse District East", 28.6100, 77.3000),
        ("Financial Center Square", 28.6320, 77.2180),
        ("Suburban Bus Terminal", 28.5800, 77.3200),
        ("Airport Aerocity Zone", 28.5500, 77.1200),
        ("Medical Campus Perimeter", 28.5670, 77.2100),
        ("West End Market Alley", 28.6350, 77.1200),
        ("South Hillside Enclave", 28.5100, 77.1500),
        ("Northern Bypass Junction", 28.7100, 77.1800),
        ("Central Park Avenue", 28.6200, 77.2150),
        ("East Industrial Extension", 28.6000, 77.3300)
    ]
    
    time_of_day_list = ["Morning", "Afternoon", "Evening", "Night", "Late Night"]
    crime_types = ["Harassment", "Theft", "Stalking", "Assault", "Robbery", "None/Minor"]
    
    records = []
    
    for i in range(num_samples):
        # Pick an area template with slight coordinate noise
        base_name, base_lat, base_lng = area_templates[i % len(area_templates)]
        area_name = f"{base_name}" if i < len(area_templates) else f"{base_name} Zone {i // len(area_templates) + 1}"
        lat = base_lat + np.random.uniform(-0.015, 0.015)
        lng = base_lng + np.random.uniform(-0.015, 0.015)
        
        # Environmental and safety features
        lighting_score = int(np.clip(np.random.normal(loc=6.0 if "Tech" in base_name or "Campus" in base_name else 4.0, scale=2.2), 1, 10))
        police_presence = int(np.clip(np.random.normal(loc=6.5 if "Park" in base_name or "Central" in base_name else 3.8, scale=2.0), 1, 10))
        population_density = int(np.random.uniform(2500, 22000))
        
        time_tod = np.random.choice(time_of_day_list, p=[0.25, 0.25, 0.20, 0.18, 0.12])
        
        # Crime count correlates with lighting, police presence, and time of day
        time_factor = 2.2 if time_tod in ["Night", "Late Night"] else (1.4 if time_tod == "Evening" else 0.8)
        base_crime = (10 - lighting_score) * 2.8 + (10 - police_presence) * 2.5 + (population_density / 4000.0)
        crime_count = max(1, int(np.random.poisson(max(2, base_crime * time_factor / 2.0))))
        
        crime_type = np.random.choice(crime_types, p=[0.30, 0.25, 0.20, 0.10, 0.05, 0.10])
        
        # Domain rule for target label 'is_safe' (1 = Safe, 0 = Unsafe)
        # High lighting + high police + low crime = Safe
        safety_index = (lighting_score * 3.5) + (police_presence * 3.5) - (crime_count * 0.9) - (15 if time_tod in ["Night", "Late Night"] else 0)
        is_safe = 1 if safety_index >= 28 else 0
        
        records.append({
            "area_name": area_name,
            "latitude": round(lat, 6),
            "longitude": round(lng, 6),
            "crime_count": crime_count,
            "time_of_day": time_tod,
            "crime_type": crime_type,
            "population_density": population_density,
            "lighting_score": lighting_score,
            "police_presence": police_presence,
            "is_safe": is_safe
        })
        
    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, 'synthetic_crime_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"[+] Generated synthetic dataset with {len(df)} records at: {csv_path}")
    return df

def train_and_evaluate_models():
    """
    Train Random Forest Classifier for safety prediction and K-Means for hotspot clustering.
    Saves models and metrics.
    """
    csv_path = os.path.join(DATA_DIR, 'synthetic_crime_data.csv')
    if not os.path.exists(csv_path):
        df = generate_synthetic_data(800)
    else:
        df = pd.read_csv(csv_path)
        
    print("\n=======================================================")
    print(" SHESHIELD AI - MODEL TRAINING & EVALUATION REPORT")
    print("=======================================================\n")
    print(f"Total dataset records: {len(df)}")
    print("Class Distribution:")
    print(df['is_safe'].value_counts().to_string())
    
    # Feature Engineering
    # Encode categorical features: time_of_day
    time_mapping = {"Morning": 1, "Afternoon": 2, "Evening": 3, "Night": 4, "Late Night": 5}
    df['time_of_day_num'] = df['time_of_day'].map(time_mapping).fillna(3)
    
    # One-hot encode crime_type
    df_encoded = pd.get_dummies(df, columns=['crime_type'], drop_first=False)
    
    feature_cols = [
        'crime_count', 'population_density', 'lighting_score', 
        'police_presence', 'time_of_day_num'
    ] + [col for col in df_encoded.columns if col.startswith('crime_type_')]
    
    X = df_encoded[feature_cols]
    y = df_encoded['is_safe']
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 1. Random Forest Classifier
    rf_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_split=4,
        random_state=42
    )
    rf_model.fit(X_train_scaled, y_train)
    
    y_pred = rf_model.predict(X_test_scaled)
    y_proba = rf_model.predict_proba(X_test_scaled)
    
    # Baseline comparison model (simple Logistic Regression or Dummy)
    from sklearn.dummy import DummyClassifier
    baseline_model = DummyClassifier(strategy='most_frequent')
    baseline_model.fit(X_train, y_train)
    base_pred = baseline_model.predict(X_test)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    base_acc = accuracy_score(y_test, base_pred)
    
    print("\n--- RANDOM FOREST CLASSIFIER METRICS ---")
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec * 100:.2f}%")
    print(f"Recall    : {rec * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print(f"Baseline Accuracy (Dummy): {base_acc * 100:.2f}%")
    print("\nConfusion Matrix [ [TN, FP], [FN, TP] ]:")
    print(cm)
    
    # Feature Importance
    importances = rf_model.feature_importances_
    feat_imp_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nTop Feature Importances:")
    print(feat_imp_df.head(6).to_string(index=False))
    
    # 2. K-Means Clustering for Area Hotspots
    # Cluster areas based on location, crime count, lighting, and police presence
    cluster_features = df[['latitude', 'longitude', 'crime_count', 'lighting_score', 'police_presence']]
    cluster_scaler = StandardScaler()
    cluster_scaled = cluster_scaler.fit_transform(cluster_features)
    
    kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['cluster_id'] = kmeans_model.fit_predict(cluster_scaled)
    
    print("\n--- K-MEANS CLUSTERING SUMMARY ---")
    print("Cluster sizes:")
    print(df['cluster_id'].value_counts().to_string())
    
    # Calculate safety scores (0 to 100) for dataset areas
    def calc_safety_score(row):
        base_score = (row['lighting_score'] * 4.5) + (row['police_presence'] * 4.5) - (row['crime_count'] * 1.2)
        score = int(np.clip(base_score + 25, 5, 98))
        return score
    
    df['safety_score'] = df.apply(calc_safety_score, axis=1)
    
    # Save artifacts
    joblib.dump(rf_model, os.path.join(MODELS_DIR, 'safety_model.pkl'))
    joblib.dump(kmeans_model, os.path.join(MODELS_DIR, 'kmeans_model.pkl'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
    joblib.dump(cluster_scaler, os.path.join(MODELS_DIR, 'cluster_scaler.pkl'))
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, 'feature_names.pkl'))
    
    metrics_payload = {
        "rf_accuracy": round(float(acc), 4),
        "rf_precision": round(float(prec), 4),
        "rf_recall": round(float(rec), 4),
        "rf_f1": round(float(f1), 4),
        "baseline_accuracy": round(float(base_acc), 4),
        "confusion_matrix": cm.tolist()
    }
    with open(os.path.join(MODELS_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_payload, f, indent=2)
        
    print(f"\n[+] Saved model pickle files and metrics to: {MODELS_DIR}")
    
    # Seed SQLite local database sheshield.db
    seed_sqlite_database(df, metrics_payload)

def seed_sqlite_database(df, metrics_payload):
    """Seed local SQLite database (sheshield.db) with area data, crime records, and model metrics."""
    db_path = os.path.join(BASE_DIR, 'sheshield.db')
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS areas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        safety_score INTEGER DEFAULT 50,
        is_safe INTEGER DEFAULT 1,
        cluster_id INTEGER DEFAULT 0,
        lighting_score INTEGER DEFAULT 5,
        police_presence INTEGER DEFAULT 5,
        population_density INTEGER DEFAULT 5000,
        crime_count INTEGER DEFAULT 10,
        last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS crime_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        area_id INTEGER NOT NULL,
        crime_type TEXT NOT NULL,
        time_of_day TEXT NOT NULL,
        record_date TEXT NOT NULL,
        severity TEXT DEFAULT 'Medium',
        FOREIGN KEY (area_id) REFERENCES areas(id)
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS sos_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        location TEXT NOT NULL,
        status TEXT DEFAULT 'TRIGGERED'
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS model_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT NOT NULL,
        accuracy REAL NOT NULL,
        precision_score REAL NOT NULL,
        recall_score REAL NOT NULL,
        f1_score REAL NOT NULL,
        date_trained DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    # Populate unique areas
    unique_areas = df.groupby('area_name').agg({
        'latitude': 'first',
        'longitude': 'first',
        'safety_score': 'mean',
        'is_safe': 'first',
        'cluster_id': 'first',
        'lighting_score': 'mean',
        'police_presence': 'mean',
        'population_density': 'first',
        'crime_count': 'mean'
    }).reset_index()
    
    cursor.execute("DELETE FROM areas")
    for _, row in unique_areas.iterrows():
        cursor.execute('''
        INSERT OR REPLACE INTO areas 
        (name, latitude, longitude, safety_score, is_safe, cluster_id, lighting_score, police_presence, population_density, crime_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            row['area_name'], row['latitude'], row['longitude'],
            int(row['safety_score']), int(row['is_safe']), int(row['cluster_id']),
            int(row['lighting_score']), int(row['police_presence']),
            int(row['population_density']), int(row['crime_count'])
        ))
        
    # Populate crime records
    cursor.execute("DELETE FROM crime_records")
    cursor.execute("SELECT id, name FROM areas")
    area_map = {name: aid for aid, name in cursor.fetchall()}
    
    today = datetime.now()
    for _, row in df.iterrows():
        aid = area_map.get(row['area_name'])
        if aid:
            random_days = np.random.randint(0, 180)
            rec_date = (today - timedelta(days=int(random_days))).strftime('%Y-%m-%d')
            severity = 'High' if row['crime_type'] in ['Assault', 'Robbery'] else ('Medium' if row['crime_type'] in ['Harassment', 'Stalking'] else 'Low')
            cursor.execute('''
            INSERT INTO crime_records (area_id, crime_type, time_of_day, record_date, severity)
            VALUES (?, ?, ?, ?, ?)
            ''', (aid, row['crime_type'], row['time_of_day'], rec_date, severity))
            
    # Insert model metrics
    cursor.execute("DELETE FROM model_metrics")
    cursor.execute('''
    INSERT INTO model_metrics (model_name, accuracy, precision_score, recall_score, f1_score)
    VALUES (?, ?, ?, ?, ?)
    ''', (
        "Random Forest Classifier",
        metrics_payload['rf_accuracy'],
        metrics_payload['rf_precision'],
        metrics_payload['rf_recall'],
        metrics_payload['rf_f1']
    ))
    
    # Add initial sample SOS log if empty
    cursor.execute("SELECT COUNT(*) FROM sos_logs")
    if cursor.fetchone()[0] == 0:
        cursor.execute('''
        INSERT INTO sos_logs (location, status)
        VALUES ('Near Central Tech Park (28.6139, 77.2090)', 'RESOLVED')
        ''')
        
    conn.commit()
    conn.close()
    print(f"[+] Successfully populated local database: {db_path}")

if __name__ == '__main__':
    train_and_evaluate_models()
