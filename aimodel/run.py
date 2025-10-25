from flask import Flask, render_template_string, request, jsonify
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

print("Loading models...")
try:
    rf_model = joblib.load('fake_job_detection_model.pkl')
    print("✓ Model loaded")
except Exception as e:
    print(f"✗ Model error: {e}")
    rf_model = None

try:
    scaler = joblib.load('scaler.pkl')
    print("✓ Scaler loaded")
except Exception as e:
    print(f"✗ Scaler error: {e}")
    scaler = None

try:
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    print("✓ TF-IDF Vectorizer loaded")
except Exception as e:
    print(f"⚠ TF-IDF Vectorizer not found, creating new one")
    tfidf = TfidfVectorizer(max_features=100, stop_words='english', ngram_range=(1, 2), min_df=5)

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fake Job Detector</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; padding: 20px; }
        .container { max-width: 1200px; margin: 0 auto; }
        header { text-align: center; color: white; margin-bottom: 40px; }
        header h1 { font-size: 2.5em; margin-bottom: 10px; }
        header p { font-size: 1.1em; opacity: 0.9; }
        .main-content { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }
        @media (max-width: 1024px) { .main-content { grid-template-columns: 1fr; } }
        .card { background: white; border-radius: 15px; padding: 35px; box-shadow: 0 15px 50px rgba(0, 0, 0, 0.25); }
        .card h2 { color: #333; margin-bottom: 25px; font-size: 1.5em; border-bottom: 3px solid #667eea; padding-bottom: 10px; }
        .form-group { margin-bottom: 20px; }
        label { display: block; font-weight: 600; margin-bottom: 8px; color: #333; }
        input[type="text"], textarea { width: 100%; padding: 12px; border: 2px solid #e0e0e0; border-radius: 8px; font-size: 1em; font-family: inherit; }
        input[type="text"]:focus, textarea:focus { outline: none; border-color: #667eea; }
        textarea { resize: vertical; min-height: 100px; }
        .checkbox-group { display: flex; gap: 15px; flex-wrap: wrap; background: #f9f9f9; padding: 15px; border-radius: 8px; }
        .checkbox-item { display: flex; align-items: center; gap: 8px; }
        input[type="checkbox"] { width: 18px; height: 18px; cursor: pointer; }
        .checkbox-item label { margin: 0; cursor: pointer; font-weight: 500; }
        .btn { width: 100%; padding: 14px; border: none; border-radius: 8px; font-size: 1.1em; font-weight: 600; cursor: pointer; }
        .btn-primary { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
        .btn-primary:hover { transform: translateY(-2px); box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4); }
        .result-section { display: none; }
        .result-section.active { display: block; animation: slideIn 0.5s ease; }
        @keyframes slideIn { from { opacity: 0; } to { opacity: 1; } }
        .prediction-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 25px; padding-bottom: 20px; border-bottom: 2px solid #e0e0e0; }
        .prediction-result { font-size: 3em; font-weight: 700; }
        .prediction-result.fake { color: #e74c3c; }
        .prediction-result.real { color: #27ae60; }
        
        /* Chart styles */
        .chart-block { margin-bottom: 25px; padding-top: 15px; border-top: 1px solid #eee; }
        .chart-block:first-of-type { border-top: none; padding-top: 0; }
        .confidence-heading {
            text-align: center;
            font-size: 1.3em;
            color: #555;
            margin: 20px 0 15px;
            font-weight: 600;
        }
        .chart-container {
            position: relative;
            width: 180px;
            height: 180px;
            margin: 0 auto 20px;
        }
        .chart-percent {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            font-size: 2.2em;
            font-weight: 700;
            color: #333;
        }
        .analysis-chart-container {
            position: relative;
            width: 100%;
            height: 300px; /* Adjust height as needed */
            margin-top: 20px;
        }


        .risk-badge { display: inline-block; padding: 10px 20px; border-radius: 25px; font-weight: 700; font-size: 0.9em; }
        .risk-badge.very-high { background: #ffebee; color: #c62828; }
        .risk-badge.high { background: #fff3e0; color: #e65100; }
        .risk-badge.medium { background: #fff9c4; color: #f57f17; }
        .risk-badge.low { background: #e8f5e9; color: #2e7d32; }
        .message { background: #f5f5f5; border-left: 5px solid #667eea; padding: 18px; border-radius: 8px; margin: 20px 0; line-height: 1.7; }
        .analysis { margin-top: 25px; padding: 20px; background: #f9f9f9; border-radius: 10px; }
        .analysis h3 { font-size: 1.1em; margin-bottom: 15px; color: #333; }
        /* Removed old analysis-item styles as they are replaced by the chart */
        .loading { display: none; text-align: center; padding: 40px; }
        .spinner { border: 5px solid #f3f3f3; border-top: 5px solid #667eea; border-radius: 50%; width: 50px; height: 50px; animation: spin 1s linear infinite; margin: 0 auto 20px; }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .error { background: #ffebee; border-left: 5px solid #c62828; color: #c62828; padding: 15px; border-radius: 8px; margin-top: 15px; display: none; }
        .error.show { display: block; }
        footer { text-align: center; color: white; margin-top: 50px; opacity: 0.8; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Fake Job Detector</h1>
            <p>AI-Powered Fraud Detection for Job Postings</p>
        </header>

        <div class="main-content">
            <div class="card">
                <h2>Job Posting Details</h2>
                <form id="predictionForm">
                    <div class="form-group">
                        <label for="jobTitle">Job Title</label>
                        <input type="text" id="jobTitle" placeholder="e.g., Software Engineer">
                    </div>
                    <div class="form-group">
                        <label for="description">Job Description *</label>
                        <textarea id="description" placeholder="Paste the full job description..." required></textarea>
                    </div>
                    <div class="form-group">
                        <label for="requirements">Requirements</label>
                        <textarea id="requirements" placeholder="List job requirements..."></textarea>
                    </div>
                    <div class="form-group">
                        <label for="benefits">Benefits</label>
                        <textarea id="benefits" placeholder="List benefits..."></textarea>
                    </div>
                    <div class="form-group">
                        <label>Additional Information</label>
                        <div class="checkbox-group">
                            <div class="checkbox-item">
                                <input type="checkbox" id="hasLogo">
                                <label for="hasLogo">Has Logo</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="hasQuestions">
                                <label for="hasQuestions">Has Questions</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="hasSalary" checked>
                                <label for="hasSalary">Salary</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="hasLocation" checked>
                                <label for="hasLocation">Location</label>
                            </div>
                        </div>
                    </div>
                    <button type="submit" class="btn btn-primary">Analyze Job</button>
                    <div class="error" id="error"></div>
                </form>
            </div>

            <div class="card">
                <h2>Results</h2>
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Analyzing...</p>
                </div>
                <div class="result-section" id="resultSection">
                    <div class="prediction-header">
                        <div class="prediction-result" id="predictionResult"></div>
                        <div class="risk-badge" id="riskBadge"></div>
                    </div>

                    <div class="chart-block">
                        <h3 class="confidence-heading">Confidence Score</h3>
                        <div class="chart-container">
                            <canvas id="confidenceChart"></canvas>
                            <div class="chart-percent" id="confidencePercent">0%</div>
                        </div>
                    </div>

                    <div class="message" id="message"></div>
                    
                    <div class="analysis chart-block">
                        <h3>Feature Analysis</h3>
                        <div class="analysis-chart-container">
                            <canvas id="featureAnalysisChart"></canvas>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        <footer>
            <p>Fake Job Detector - Powered by Machine Learning</p>
        </footer>
    </div>

    <script>
        let confidenceChart;
        let featureAnalysisChart; // New chart variable

        // Function to create or update the Confidence Donut chart
        function createOrUpdateConfidenceChart(percent, isFake) {
            const ctx = document.getElementById('confidenceChart').getContext('2d');
            
            const chartColor = isFake ? '#e74c3c' : '#27ae60'; // FAKE = Red, REAL = Green
            const remainingColor = '#f0f0f0'; // Light gray for the rest of the circle
            
            const data = {
                datasets: [{
                    data: [percent, 100 - percent],
                    backgroundColor: [chartColor, remainingColor],
                    borderColor: ['#fff', '#fff'],
                    borderWidth: 2,
                    cutout: '80%', // Makes it a donut
                }]
            };

            const options = {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: { enabled: false }
                },
                animation: {
                    animateScale: true,
                    animateRotate: true
                }
            };

            if (confidenceChart) {
                confidenceChart.data.datasets[0].data = [percent, 100 - percent];
                confidenceChart.data.datasets[0].backgroundColor = [chartColor, remainingColor];
                confidenceChart.update();
            } else {
                confidenceChart = new Chart(ctx, {
                    type: 'doughnut',
                    data: data,
                    options: options
                });
            }
        }

        // NEW: Function to create or update the Feature Analysis Bar Chart
        function createOrUpdateFeatureAnalysisChart(analysisData) {
            const ctx = document.getElementById('featureAnalysisChart').getContext('2d');
            
            // Prepare data for the bar chart
            const labels = [];
            const values = [];
            const backgroundColors = [];

            // A simple heuristic for visualization:
            // Longer descriptions/requirements are usually good.
            // Having logo, questions, salary, location are usually good.
            // Adjust ranges and colors based on what generally indicates legitimacy or fakery.
            // These thresholds are illustrative and can be fine-tuned.
            
            // Description Length
            labels.push('Description Length');
            values.push(analysisData.description_length);
            backgroundColors.push(analysisData.description_length > 500 ? '#27ae60' : (analysisData.description_length > 100 ? '#f39c12' : '#e74c3c')); // Green for long, orange for medium, red for short

            // Requirements Length
            labels.push('Requirements Length');
            values.push(analysisData.requirements_length);
            backgroundColors.push(analysisData.requirements_length > 200 ? '#27ae60' : (analysisData.requirements_length > 50 ? '#f39c12' : '#e74c3c'));

            // Company Logo
            labels.push('Company Logo');
            values.push(analysisData.has_company_logo ? 1 : 0); // 1 for Yes, 0 for No
            backgroundColors.push(analysisData.has_company_logo ? '#27ae60' : '#e74c3c');

            // Has Questions
            labels.push('Has Questions');
            values.push(analysisData.has_questions ? 1 : 0);
            backgroundColors.push(analysisData.has_questions ? '#27ae60' : '#f39c12'); // Questions might be neutral or good

            // Salary Provided
            labels.push('Salary Provided');
            values.push(analysisData.salary_provided ? 1 : 0);
            backgroundColors.push(analysisData.salary_provided ? '#27ae60' : '#e74c3c');

            // Location Provided
            labels.push('Location Provided');
            values.push(analysisData.location_provided ? 1 : 0);
            backgroundColors.push(analysisData.location_provided ? '#27ae60' : '#e74c3c');


            const data = {
                labels: labels,
                datasets: [{
                    label: 'Feature Value/Indicator',
                    data: values,
                    backgroundColor: backgroundColors,
                    borderColor: backgroundColors.map(color => color.replace('rgb', 'rgba').replace(')', ', 0.8)')), // Slightly darker border
                    borderWidth: 1
                }]
            };

            const options = {
                responsive: true,
                maintainAspectRatio: false,
                indexAxis: 'y', // Makes it a horizontal bar chart
                scales: {
                    x: {
                        beginAtZero: true,
                        // For numerical features (lengths), we want a numeric scale.
                        // For boolean (0/1) features, we might want to hide ticks or customize.
                        // Chart.js handles this pretty well, but we can fine-tune if needed.
                        grid: {
                            display: false // Hide vertical grid lines
                        },
                        ticks: {
                            callback: function(value, index, ticks) {
                                // Customizing tick labels for boolean values
                                if (labels[index] === 'Company Logo' || labels[index] === 'Has Questions' || labels[index] === 'Salary Provided' || labels[index] === 'Location Provided') {
                                    return value === 1 ? 'Yes' : 'No';
                                }
                                return value; // For numerical lengths
                            }
                        }
                    },
                    y: {
                        grid: {
                            display: false // Hide horizontal grid lines
                        }
                    }
                },
                plugins: {
                    legend: {
                        display: false // Hide the legend for single dataset
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                const label = context.dataset.label || '';
                                const featureName = context.label;
                                const value = context.parsed.x;
                                if (featureName === 'Company Logo' || featureName === 'Has Questions' || featureName === 'Salary Provided' || featureName === 'Location Provided') {
                                    return featureName + ': ' + (value === 1 ? 'Yes' : 'No');
                                } else if (featureName.includes('Length')) {
                                     return featureName + ': ' + value + ' chars';
                                }
                                return label + ': ' + value;
                            }
                        }
                    }
                }
            };

            if (featureAnalysisChart) {
                featureAnalysisChart.data.labels = labels;
                featureAnalysisChart.data.datasets[0].data = values;
                featureAnalysisChart.data.datasets[0].backgroundColor = backgroundColors;
                featureAnalysisChart.data.datasets[0].borderColor = backgroundColors.map(color => color.replace('rgb', 'rgba').replace(')', ', 0.8)'));
                featureAnalysisChart.update();
            } else {
                featureAnalysisChart = new Chart(ctx, {
                    type: 'bar',
                    data: data,
                    options: options
                });
            }
        }


        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const errorDiv = document.getElementById('error');
            errorDiv.classList.remove('show');

            const description = document.getElementById('description').value.trim();
            if (!description) {
                errorDiv.textContent = 'Enter a job description!';
                errorDiv.classList.add('show');
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('resultSection').classList.remove('active');

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        job_title: document.getElementById('jobTitle').value,
                        description: description,
                        requirements: document.getElementById('requirements').value,
                        benefits: document.getElementById('benefits').value,
                        has_logo: document.getElementById('hasLogo').checked,
                        has_questions: document.getElementById('hasQuestions').checked,
                        salary_provided: document.getElementById('hasSalary').checked,
                        location_provided: document.getElementById('hasLocation').checked
                    })
                });

                const result = await response.json();
                
                if (result.error) {
                    errorDiv.textContent = 'Error: ' + result.error;
                    errorDiv.classList.add('show');
                    return;
                }
                
                const confidence = result.confidence * 100;
                const isFake = result.prediction === 'FAKE';

                document.getElementById('predictionResult').textContent = result.prediction;
                document.getElementById('predictionResult').className = 'prediction-result ' + (isFake ? 'fake' : 'real');
                document.getElementById('riskBadge').textContent = result.risk_level;
                document.getElementById('riskBadge').className = 'risk-badge ' + result.risk_level.toLowerCase().replace(/ /g, '-');
                document.getElementById('message').textContent = result.message;

                const percentText = document.getElementById('confidencePercent');
                percentText.textContent = confidence.toFixed(1) + '%';
                percentText.style.color = isFake ? '#e74c3c' : '#27ae60';
                
                createOrUpdateConfidenceChart(confidence, isFake); // Update Confidence Donut

                // NEW: Update Feature Analysis Bar Chart
                createOrUpdateFeatureAnalysisChart(result.analysis);

                document.getElementById('resultSection').classList.add('active');
            } catch (error) {
                errorDiv.textContent = 'Error: ' + error.message;
                errorDiv.classList.add('show');
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        });
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if rf_model is None or scaler is None:
            return jsonify({'error': 'Models not loaded'}), 500

        data = request.json
        description = data.get('description', '').strip()
        requirements = data.get('requirements', '').strip()
        benefits = data.get('benefits', '').strip()
        job_title = data.get('job_title', '').strip()

        if not description:
            return jsonify({'error': 'Description required'}), 400

        has_logo = int(data.get('has_logo', 0))
        has_questions = int(data.get('has_questions', 0))
        salary_provided = int(data.get('salary_provided', 0))
        location_provided = int(data.get('location_provided', 0))

        # Create numerical features
        features_list = [
            len(description),
            len(requirements),
            len(job_title),
            has_logo,
            has_questions,
            salary_provided,
            location_provided
        ]

        # Create text features
        text = description + ' ' + requirements + ' ' + benefits
        
        try:
            tfidf_features = tfidf.fit_transform([text]).toarray()
        except:
            tfidf_features = np.zeros((1, 100))

        # Combine features
        X = np.concatenate([features_list, tfidf_features.flatten()]).reshape(1, -1)

        # Ensure correct dimensions
        expected_features = scaler.n_features_in_
        if X.shape[1] < expected_features:
            X = np.pad(X, ((0, 0), (0, expected_features - X.shape[1])), mode='constant')
        elif X.shape[1] > expected_features:
            X = X[:, :expected_features]

        # Scale and predict
        X_scaled = scaler.transform(X)
        prediction = int(rf_model.predict(X_scaled)[0])
        probability = float(rf_model.predict_proba(X_scaled)[0, 1])

        # Risk level
        if probability >= 0.8:
            risk_level = 'VERY HIGH'
        elif probability >= 0.6:
            risk_level = 'HIGH'
        elif probability >= 0.4:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'LOW'

        # Message
        if prediction == 1:
            if probability >= 0.9:
                message = "Strong fraud indicators detected. Exercise extreme caution."
            elif probability >= 0.7:
                message = "Suspicious characteristics found. Verify details before applying."
            else:
                message = "Some suspicious characteristics. Proceed carefully."
        else:
            message = "Appears to be a legitimate job posting."

        return jsonify({
            'prediction': 'FAKE' if prediction == 1 else 'REAL',
            'confidence': probability,
            'risk_level': risk_level,
            'message': message,
            'analysis': {
                'description_length': len(description),
                'requirements_length': len(requirements),
                'has_company_logo': bool(has_logo),
                'has_questions': bool(has_questions),
                'salary_provided': bool(salary_provided),
                'location_provided': bool(location_provided)
            }
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting server...")
    app.run(debug=True, port=5000)