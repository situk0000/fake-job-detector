import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("FAKE JOB DETECTOR - MODEL TRAINING")
print("="*60)

# Step 1: Load Data
print("\n[1/6] Loading dataset...")
try:
    df = pd.read_csv('fake_job_postings.csv')
    print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
except FileNotFoundError:
    print("✗ Error: fake_job_postings.csv not found!")
    print("Make sure the CSV file is in the backend folder")
    exit()

# Step 2: Data Preprocessing
print("\n[2/6] Preprocessing data...")

# Check column names
print(f"Columns: {df.columns.tolist()}")

# Map column names to standard names
df['description'] = df['description'].fillna('')
df['requirements'] = df['requirements'].fillna('')
df['benefits'] = df['benefits'].fillna('')
df['title'] = df['title'].fillna('')

# Create text features
df['text_combined'] = (df['description'] + ' ' + 
                       df['requirements'] + ' ' + 
                       df['benefits'])

# Create numerical features
df['description_length'] = df['description'].str.len()
df['requirements_length'] = df['requirements'].str.len()
df['title_length'] = df['title'].str.len()
df['has_company_logo'] = df['has_company_logo'].fillna(0).astype(int)
df['has_questions'] = df['has_questions'].fillna(0).astype(int)
df['salary_provided'] = (~df['salary_range'].isnull()).astype(int)
df['location_provided'] = (~df['location'].isnull()).astype(int)

print("✓ Data preprocessing complete")
print(f"  - Description length: min={df['description_length'].min()}, max={df['description_length'].max()}")
print(f"  - Has company logo: {df['has_company_logo'].sum()} yes")
print(f"  - Salary provided: {df['salary_provided'].sum()} yes")

# Step 3: Feature Engineering with TF-IDF
print("\n[3/6] Creating TF-IDF features...")

tfidf = TfidfVectorizer(
    max_features=100, 
    stop_words='english', 
    ngram_range=(1, 2), 
    min_df=5,
    max_df=0.8
)

tfidf_features = tfidf.fit_transform(df['text_combined']).toarray()
tfidf_df = pd.DataFrame(
    tfidf_features, 
    columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
)

print(f"✓ TF-IDF features created: {tfidf_features.shape[1]} features")

# Step 4: Combine all features
print("\n[4/6] Combining features...")

df_numeric = df[[
    'description_length', 
    'requirements_length', 
    'title_length',
    'has_company_logo', 
    'has_questions', 
    'salary_provided', 
    'location_provided'
]].copy()

X = pd.concat([df_numeric.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)
y = df['fraudulent']

print(f"✓ Feature matrix shape: {X.shape}")
print(f"✓ Class distribution:")
print(f"  - Real jobs: {(y==0).sum()}")
print(f"  - Fake jobs: {(y==1).sum()}")

# Step 5: Train-Test Split and Scaling
print("\n[5/6] Splitting and scaling data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Training set: {X_train_scaled.shape}")
print(f"✓ Test set: {X_test_scaled.shape}")

# Step 6: Train Random Forest Model
print("\n[6/6] Training Random Forest model...")

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

rf_model.fit(X_train_scaled, y_train)

# Evaluate model
y_pred = rf_model.predict(X_test_scaled)
y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f"✓ Model training complete")
print(f"\nModel Performance:")
print(f"  - Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  - AUC-ROC: {auc:.4f}")

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Real', 'Fake']))

# Save all components
print("\n" + "="*60)
print("SAVING MODEL COMPONENTS")
print("="*60)

joblib.dump(rf_model, 'fake_job_detection_model.pkl')
print("✓ Model saved: fake_job_detection_model.pkl")

joblib.dump(scaler, 'scaler.pkl')
print("✓ Scaler saved: scaler.pkl")

joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
print("✓ TF-IDF Vectorizer saved: tfidf_vectorizer.pkl")

feature_names = list(X.columns)
import pickle
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("✓ Feature names saved: feature_names.pkl")

metrics = {
    'accuracy': accuracy,
    'auc': auc,
    'n_features': X.shape[1],
    'n_estimators': 200
}
with open('model_metrics.pkl', 'wb') as f:
    pickle.dump(metrics, f)
print("✓ Metrics saved: model_metrics.pkl")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print("\nAll files saved successfully:")
print("  1. fake_job_detection_model.pkl")
print("  2. scaler.pkl")
print("  3. tfidf_vectorizer.pkl")
print("  4. feature_names.pkl")
print("  5. model_metrics.pkl")
print("\nYour model is ready for deployment!")
print("Run: python run.py")
print("="*60)