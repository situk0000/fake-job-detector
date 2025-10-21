# Fake Job Detector

AI-powered machine learning application to detect fraudulent job postings.

## Features

- Machine learning model using Random Forest (200 trees)
- Flask backend API
- Beautiful HTML/CSS frontend
- Real-time fraud detection
- Confidence scoring and risk assessment

## Project Structure
```
fake-job-detector/
├── aimodel/
│   ├── run.py                          # Main Flask app (frontend + backend combined)
│   ├── train.py                        # Model training script
│   ├── fake_job_detection_model.pkl    # Trained model
│   ├── scaler.pkl                      # Feature scaler
│   ├── tfidf_vectorizer.pkl            # TF-IDF vectorizer
│   ├── feature_names.pkl               # Feature names
│   ├── model_metrics.pkl               # Model metrics
│   └── requirements.txt                # Python dependencies
├── data/
│   └── fake_job_postings.csv           # Training dataset
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. Clone the repository:
```bash
git clone https://github.com/situk0000/fake-job-detector.git
cd fake-job-detector
```

2. Install dependencies:
```bash
cd aimodel
pip install -r requirements.txt
```

3. Train the model (first time):
```bash
python train.py
```

## Usage

### Run the Application
```bash
cd aimodel
python run.py
```

Then open your browser to: `http://localhost:5000`

## How It Works

The model analyzes job postings using:

1. **Numerical Features:**
   - Description length
   - Requirements length
   - Company logo presence
   - Salary information
   - Location details
   - Application questions

2. **Text Features:**
   - TF-IDF vectorization
   - Suspicious phrase detection
   - Language patterns

3. **Machine Learning:**
   - Random Forest Classifier (200 trees)
   - Confidence score (0-100%)
   - Risk level assessment

## Model Performance

- Accuracy: ~85-90%
- AUC-ROC: ~0.92
- Precision: High (few false positives)
- Recall: Good (catches most fakes)

