from flask import Flask, render_template, request, flash, redirect, url_for, send_file, jsonify
import pandas as pd
import os
import json
import numpy as np
from datetime import datetime

# Import utility modules
from utils.preprocessing import load_latest_dataset, prepare_features, save_metadata, load_metadata
from utils.train_rf import train_random_forest
from utils.train_lstm import train_lstm
from utils.metrics import calculate_metrics, save_metrics, load_metrics, select_best_model
from utils.risk import calculate_risk_distribution, classify_risk, get_risk_reason
from utils.pdf_report import generate_pdf_report

app = Flask(__name__)
app.secret_key = 'smart_groundwater_monitoring_secret_key_2024'

# Configuration
UPLOAD_FOLDER = os.path.join("dataset", "uploads")
MODELS_FOLDER = "models"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create necessary folders
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)
os.makedirs("static/reports", exist_ok=True)


@app.route("/")
def home():
    """Home page"""
    return render_template("home.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Upload dataset page"""
    table = None
    error = None
    info = None
    missing = None

    if request.method == "POST":
        file = request.files.get("file")

        if not file or file.filename == "":
            error = "No file selected!"
            return render_template("upload.html", table=None, error=error, info=None, missing=None)

        # Ensure upload folder exists
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

        save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(save_path)

        try:
            df = pd.read_csv(save_path)

            # Dataset info
            info = {
                "rows": df.shape[0],
                "cols": df.shape[1],
                "columns": list(df.columns)
            }

            # Missing values count
            missing = df.isnull().sum().to_dict()

            # Preview table
            table = df.head(20).to_html(
                classes="table table-bordered table-striped table-hover",
                index=False,
                escape=False
            )

            # Save metadata about uploaded file
            metadata = {
                'latest_dataset': save_path,
                'dataset_info': {
                    'filename': file.filename,
                    'rows': df.shape[0],
                    'cols': df.shape[1],
                    'columns': list(df.columns),
                    'missing_values': int(df.isnull().sum().sum())
                }
            }
            save_metadata(metadata)

            flash("Dataset uploaded successfully!", "success")

        except Exception as e:
            error = f"Error reading CSV file: {str(e)}"
            flash(error, "error")

    return render_template("upload.html", table=table, error=error, info=info, missing=missing)


@app.route("/train", methods=["GET", "POST"])
def train():
    """Train models page"""
    training_status = None

    if request.method == "POST":
        try:
            # Load latest dataset
            result = load_latest_dataset()
            if result is None:
                flash("No dataset found. Please upload a dataset first.", "error")
                return render_template("train.html", training_status=None)

            df, file_path = result

            # Train Random Forest
            try:
                rf_model, rf_scaler, rf_X_test, rf_y_test, rf_y_pred, feature_names = train_random_forest(df)
                rf_metrics = calculate_metrics(rf_y_test, rf_y_pred)
            except Exception as e:
                flash(f"Error training Random Forest: {str(e)}", "error")
                return render_template("train.html", training_status={'status': 'error', 'message': str(e)})

            # Train LSTM
            try:
                lstm_model, lstm_scaler, lstm_y_scaler, lstm_X_test, lstm_y_test, lstm_y_pred = train_lstm(df, epochs=30)
                lstm_metrics = calculate_metrics(lstm_y_test, lstm_y_pred)
            except Exception as e:
                flash(f"Error training LSTM: {str(e)}", "error")
                return render_template("train.html", training_status={'status': 'error', 'message': str(e)})

            # Save metrics
            save_metrics(rf_metrics, lstm_metrics)

            # Select best model
            metrics = {'rf': rf_metrics, 'lstm': lstm_metrics}
            best_model = select_best_model(metrics)

            # Update metadata
            metadata = load_metadata()
            if metadata is None:
                metadata = {}
            
            metadata['best_model'] = best_model
            metadata['training_date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            metadata['latest_dataset'] = file_path
            save_metadata(metadata)

            flash("Models trained successfully!", "success")
            training_status = {'status': 'success'}

        except Exception as e:
            flash(f"Training error: {str(e)}", "error")
            training_status = {'status': 'error', 'message': str(e)}

    return render_template("train.html", training_status=training_status)


@app.route("/evaluate")
def evaluate():
    """Evaluate models page"""
    error = None
    metrics = None
    best_model = None

    try:
        metrics = load_metrics()
        if metrics is None:
            error = "No model metrics found. Please train the models first."
        else:
            # Select best model
            best_model = select_best_model(metrics)
            # Convert to title case
            best_model = "Random Forest" if best_model == "rf" else "LSTM"
    except Exception as e:
        error = f"Error loading metrics: {str(e)}"

    return render_template("evaluate.html", error=error, metrics=metrics, best_model=best_model)


@app.route("/dashboard")
def dashboard():
    """Dashboard page"""
    error = None
    dashboard_data = None
    selected_model = request.args.get('model', 'best')
    
    # Get threshold values from query params
    safe_threshold = float(request.args.get('safe', 60))
    moderate_threshold = float(request.args.get('moderate', 40))
    critical_threshold = float(request.args.get('critical', 0))

    try:
        # Load latest dataset
        result = load_latest_dataset()
        if result is None:
            error = "No dataset found. Please upload a dataset first."
            return render_template("dashboard.html", error=error, dashboard_data=None, selected_model=selected_model)

        df, file_path = result

        # Load metrics to determine best model
        metrics = load_metrics()
        if metrics is None:
            error = "No trained models found. Please train the models first."
            return render_template("dashboard.html", error=error, dashboard_data=None, selected_model=selected_model)

        best_model_name = select_best_model(metrics)
        
        # Determine which model to use
        if selected_model == 'best':
            model_to_use = best_model_name
        elif selected_model == 'rf':
            model_to_use = 'rf'
        else:
            model_to_use = 'lstm'

        # Load models and make predictions
        if model_to_use == 'rf':
            import joblib
            try:
                rf_model = joblib.load("models/rf_model.pkl")
                scaler = joblib.load("models/scaler.pkl")
                X, y, feature_names = prepare_features(df)
                X_scaled = scaler.transform(X)
                predictions = rf_model.predict(X_scaled)
                actual_values = y.values
            except Exception as e:
                error = f"Error loading RF model: {str(e)}"
                return render_template("dashboard.html", error=error, dashboard_data=None, selected_model=selected_model)
        else:
            # LSTM
            try:
                from tensorflow import keras
                lstm_model = keras.models.load_model("models/lstm_model.h5")
                import joblib
                lstm_scaler = joblib.load("models/lstm_scaler.pkl")
                lstm_y_scaler = joblib.load("models/lstm_y_scaler.pkl")
                
                X_seq, y_seq = prepare_lstm_data(df, sequence_length=10)
                if X_seq.ndim == 2:
                    X_seq = X_seq.reshape((X_seq.shape[0], X_seq.shape[1], 1))
                
                X_seq_scaled = lstm_scaler.transform(X_seq.reshape(-1, X_seq.shape[-1])).reshape(X_seq.shape)
                y_pred_scaled = lstm_model.predict(X_seq_scaled, verbose=0)
                predictions = lstm_y_scaler.inverse_transform(y_pred_scaled).flatten()
                actual_values = y_seq
            except Exception as e:
                error = f"Error loading LSTM model: {str(e)}"
                return render_template("dashboard.html", error=error, dashboard_data=None, selected_model=selected_model)

        # Calculate KPIs
        avg_groundwater = float(np.mean(actual_values))
        min_groundwater = float(np.min(actual_values))
        max_groundwater = float(np.max(actual_values))

        # Calculate risk distribution
        risk_dist = calculate_risk_distribution(predictions, safe_threshold, moderate_threshold)
        critical_risk_pct = risk_dist['critical_pct']

        # Prepare chart data (limit to 100 points for performance)
        n_points = min(100, len(actual_values))
        indices = np.linspace(0, len(actual_values) - 1, n_points, dtype=int)
        
        chart_labels = [str(i) for i in range(n_points)]
        actual_chart = actual_values[indices].tolist()
        predicted_chart = predictions[indices].tolist()

        # Get rainfall and soil moisture for charts
        rainfall_values = []
        soil_moisture_values = []
        
        if 'rainfall' in df.columns:
            rainfall_values = df['rainfall'].fillna(0).values[indices].tolist()
        elif any('rain' in col.lower() for col in df.columns):
            rain_col = [col for col in df.columns if 'rain' in col.lower()][0]
            rainfall_values = df[rain_col].fillna(0).values[indices].tolist()
        else:
            rainfall_values = [0] * n_points

        if 'soil_moisture' in df.columns:
            soil_moisture_values = df['soil_moisture'].fillna(0).values[indices].tolist()
        elif any('soil' in col.lower() or 'moisture' in col.lower() for col in df.columns):
            soil_col = [col for col in df.columns if 'soil' in col.lower() or 'moisture' in col.lower()][0]
            soil_moisture_values = df[soil_col].fillna(0).values[indices].tolist()
        else:
            soil_moisture_values = [0] * n_points

        # Get feature values for risk explanation (use latest prediction)
        latest_prediction = float(predictions[-1])
        latest_rainfall = rainfall_values[-1] if rainfall_values else None
        latest_soil_moisture = soil_moisture_values[-1] if soil_moisture_values else None
        
        # Get temperature and humidity if available
        latest_temperature = None
        latest_humidity = None
        if 'temperature' in df.columns:
            latest_temperature = float(df['temperature'].fillna(0).iloc[-1])
        elif any('temp' in col.lower() for col in df.columns):
            temp_col = [col for col in df.columns if 'temp' in col.lower()][0]
            latest_temperature = float(df[temp_col].fillna(0).iloc[-1])
        
        if 'humidity' in df.columns:
            latest_humidity = float(df['humidity'].fillna(0).iloc[-1])
        elif any('humid' in col.lower() for col in df.columns):
            humid_col = [col for col in df.columns if 'humid' in col.lower()][0]
            latest_humidity = float(df[humid_col].fillna(0).iloc[-1])

        # Calculate risk explanations for each level
        # Use average values for each risk category
        avg_safe_pred = np.mean([p for p in predictions if p >= safe_threshold]) if any(p >= safe_threshold for p in predictions) else safe_threshold + 10
        avg_moderate_pred = np.mean([p for p in predictions if moderate_threshold <= p < safe_threshold]) if any(moderate_threshold <= p < safe_threshold for p in predictions) else (safe_threshold + moderate_threshold) / 2
        avg_critical_pred = np.mean([p for p in predictions if p < moderate_threshold]) if any(p < moderate_threshold for p in predictions) else moderate_threshold - 10

        # Get average feature values
        avg_rainfall = np.mean(rainfall_values) if rainfall_values else None
        avg_soil_moisture = np.mean(soil_moisture_values) if soil_moisture_values else None
        avg_temperature = latest_temperature if latest_temperature else None
        avg_humidity = latest_humidity if latest_humidity else None

        # Generate risk explanations
        safe_explanation = get_risk_reason(
            avg_safe_pred, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
            safe_threshold, moderate_threshold
        ) if risk_dist['safe'] > 0 else None

        moderate_explanation = get_risk_reason(
            avg_moderate_pred, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
            safe_threshold, moderate_threshold
        ) if risk_dist['moderate'] > 0 else None

        critical_explanation = get_risk_reason(
            avg_critical_pred, avg_rainfall, avg_soil_moisture, avg_temperature, avg_humidity,
            safe_threshold, moderate_threshold
        ) if risk_dist['critical'] > 0 else None

        # Current status explanation (based on latest prediction)
        current_status = get_risk_reason(
            latest_prediction, latest_rainfall, latest_soil_moisture, latest_temperature, latest_humidity,
            safe_threshold, moderate_threshold
        )

        dashboard_data = {
            'kpis': {
                'avg_groundwater': avg_groundwater,
                'min_groundwater': min_groundwater,
                'max_groundwater': max_groundwater,
                'critical_risk_pct': critical_risk_pct
            },
            'risk_distribution': {
                'safe': risk_dist['safe'],
                'moderate': risk_dist['moderate'],
                'critical': risk_dist['critical']
            },
            'chart_labels': chart_labels,
            'actual_values': actual_chart,
            'predicted_values': predicted_chart,
            'rainfall_values': rainfall_values,
            'soil_moisture_values': soil_moisture_values,
            'thresholds': {
                'safe': safe_threshold,
                'moderate': moderate_threshold,
                'critical': critical_threshold
            },
            'risk_explanations': {
                'safe': safe_explanation,
                'moderate': moderate_explanation,
                'critical': critical_explanation,
                'current_status': current_status
            }
        }

        # Update metadata with risk distribution and latest prediction
        metadata = load_metadata()
        if metadata:
            metadata['risk_distribution'] = risk_dist
            metadata['latest_prediction'] = latest_prediction
            metadata['risk_explanations'] = {
                'current_status': current_status,
                'safe': safe_explanation,
                'moderate': moderate_explanation,
                'critical': critical_explanation
            }
            save_metadata(metadata)

    except Exception as e:
        error = f"Error loading dashboard: {str(e)}"

    return render_template("dashboard.html", error=error, dashboard_data=dashboard_data, selected_model=selected_model)


@app.route("/report")
def report():
    """Generate and download PDF report"""
    try:
        # Generate PDF
        pdf_path = generate_pdf_report()
        
        if os.path.exists(pdf_path):
            return send_file(pdf_path, as_attachment=True, download_name="groundwater_monitoring_report.pdf")
        else:
            flash("Error generating PDF report.", "error")
            return redirect(url_for('home'))
    except Exception as e:
        flash(f"Error generating report: {str(e)}", "error")
        return redirect(url_for('home'))


if __name__ == "__main__":
    app.run(debug=True, host='127.0.0.1', port=5000)
