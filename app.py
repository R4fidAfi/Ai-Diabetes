# ai_diabetes_backend/app.py

from flask import Flask, request, jsonify
from flask_cors import CORS # Import CORS
import joblib
import numpy as np
import traceback

app = Flask(__name__)
CORS(app) # Enable CORS

# --- Load Model dan Encoder ---
print("Memuat model dan encoder...")
try:
    loaded_artifacts = joblib.load('ai_diabetes_model.pkl') # Ganti nama file jika perlu
    model = loaded_artifacts['model'] 
    encoders = loaded_artifacts['label_encoders']

    gender_encoder = encoders['gender']
    smoking_history_encoder = encoders['smoking_history']

    print("Model dan encoder berhasil dimuat.")
except FileNotFoundError:
    print("Error: File 'ai_diabetes_model.pkl' tidak ditemukan di direktori backend.")
    exit(1)
except Exception as e:
    print(f"Error/encoder: {e}")
    print(traceback.format_exc())
    exit(1)

# ... (import lainnya seperti sebelumnya)

# Definisikan rentang validasi
VALID_AGE_RANGE = (0, 120)
VALID_BMI_RANGE = (10, 100) # Rentang umum, bisa disesuaikan
VALID_HBA1C_RANGE = (2.0, 15.0) # Rentang umum HbA1c
VALID_GLUCOSE_RANGE = (20, 600) # mg/dL, rentang kasar
VALID_GENDER_VALUES = ['Male', 'Female'] # Harus sesuai dengan training
VALID_SMOKING_HISTORY_VALUES = ['never', 'ever', 'former', 'current', 'not current', 'No Info'] # Harus sesuai dengan training

def validate_input(data):
    """Validasi data input dari API."""
    errors = []

    # Validasi Age
    try:
        age = float(data['age'])
        if not (VALID_AGE_RANGE[0] <= age <= VALID_AGE_RANGE[1]):
            errors.append(f"Usia ({age}) harus antara {VALID_AGE_RANGE[0]} dan {VALID_AGE_RANGE[1]}.")
    except (TypeError, ValueError):
         errors.append(f"Usia ({data.get('age')}) harus berupa angka.")

    # Validasi Hypertension
    try:
        hypertension = int(data['hypertension'])
        if hypertension not in [0, 1]:
            errors.append(f"Hipertensi ({hypertension}) harus 0 (Tidak) atau 1 (Ya).")
    except (TypeError, ValueError):
         errors.append(f"Hipertensi ({data.get('hypertension')}) harus berupa angka 0 atau 1.")

    # Validasi Heart Disease
    try:
        heart_disease = int(data['heart_disease'])
        if heart_disease not in [0, 1]:
            errors.append(f"Penyakit Jantung ({heart_disease}) harus 0 (Tidak) atau 1 (Ya).")
    except (TypeError, ValueError):
         errors.append(f"Penyakit Jantung ({data.get('heart_disease')}) harus berupa angka 0 atau 1.")

    # Validasi BMI
    try:
        bmi = float(data['bmi'])
        if not (VALID_BMI_RANGE[0] <= bmi <= VALID_BMI_RANGE[1]):
            errors.append(f"BMI ({bmi}) harus antara {VALID_BMI_RANGE[0]} dan {VALID_BMI_RANGE[1]}.")
    except (TypeError, ValueError):
         errors.append(f"BMI ({data.get('bmi')}) harus berupa angka.")

    # Validasi HbA1c
    try:
        HbA1c = float(data['HbA1c_level'])
        if not (VALID_HBA1C_RANGE[0] <= HbA1c <= VALID_HBA1C_RANGE[1]):
            errors.append(f"Level HbA1c ({HbA1c}) harus antara {VALID_HBA1C_RANGE[0]} dan {VALID_HBA1C_RANGE[1]}.")
    except (TypeError, ValueError):
         errors.append(f"Level HbA1c ({data.get('HbA1c_level')}) harus berupa angka.")

    # Validasi Glukosa Darah
    try:
        glucose = float(data['blood_glucose_level'])
        if not (VALID_GLUCOSE_RANGE[0] <= glucose <= VALID_GLUCOSE_RANGE[1]):
            errors.append(f"Glukosa Darah ({glucose}) harus antara {VALID_GLUCOSE_RANGE[0]} dan {VALID_GLUCOSE_RANGE[1]} mg/dL.")
    except (TypeError, ValueError):
         errors.append(f"Glukosa Darah ({data.get('blood_glucose_level')}) harus berupa angka.")

    # Validasi Gender
    gender = data['gender']
    if gender not in VALID_GENDER_VALUES:
        errors.append(f"Jenis Kelamin ({gender}) tidak valid. Harus salah satu dari: {', '.join(VALID_GENDER_VALUES)}.")

    # Validasi Riwayat Merokok
    smoking = data['smoking_history']
    if smoking not in VALID_SMOKING_HISTORY_VALUES:
        errors.append(f"Riwayat Merokok ({smoking}) tidak valid. Harus salah satu dari: {', '.join(VALID_SMOKING_HISTORY_VALUES)}.")

    return errors

# ... (kode lainnya seperti load model, dll.)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        json_data = request.get_json(force=True)
        required_fields = ['gender', 'age', 'hypertension', 'heart_disease', 'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']

        # Validasi keberadaan field
        for field in required_fields:
            if field not in json_data:
                return jsonify({'error': f'Missing field: {field}'}), 400

        # --- BARU: Panggil fungsi validasi ---
        validation_errors = validate_input(json_data)
        if validation_errors:
            return jsonify({'error': '; '.join(validation_errors)}), 400
        # --- Akhir BARU: Panggil fungsi validasi ---

        # Lanjutkan proses seperti sebelumnya, karena validasi lolos
        gender_raw = json_data['gender']
        age = float(json_data['age'])
        hypertension = int(json_data['hypertension'])
        heart_disease = int(json_data['heart_disease'])
        smoking_history_raw = json_data['smoking_history']
        bmi = float(json_data['bmi'])
        HbA1c_level = float(json_data['HbA1c_level'])
        blood_glucose_level = float(json_data['blood_glucose_level'])

        # Encode
        gender_encoded = gender_encoder.transform([gender_raw])[0]
        smoking_history_encoded = smoking_history_encoder.transform([smoking_history_raw])[0]

        input_features = np.array([[gender_encoded, age, hypertension, heart_disease, smoking_history_encoded, bmi, HbA1c_level, blood_glucose_level]])

        # Prediksi
        prediction_proba = model.predict_proba(input_features)[0]
        prediction_class = model.predict(input_features)[0]

        risk_probability = float(prediction_proba[1])
        risk_percentage = round(risk_probability * 100, 2)

        if risk_percentage < 30:
            risk_category = 'Rendah'
        elif risk_percentage < 70:
            risk_category = 'Sedang'
        else:
            risk_category = 'Tinggi'

        # --- Rekomendasi (sama seperti sebelumnya) ---
        recommendations = []
        if risk_category == 'Tinggi':
            recommendations.extend([
                "Konsultasikan hasil ini dengan dokter atau tenaga medis profesional.",
                "Pertimbangkan untuk melakukan pemeriksaan gula darah secara rutin.",
                "Evaluasi kembali pola makan dan gaya hidup Anda."
            ])
            if bmi > 25:
                recommendations.append("Pertimbangkan untuk menurunkan berat badan demi menjaga BMI dalam kisaran sehat.")
            if HbA1c_level >= 5.7:
                 recommendations.append("Monitor level HbA1c Anda secara berkala.")
            if blood_glucose_level >= 140:
                recommendations.append("Kontrol kadar glukosa darah Anda.")
            if hypertension == 1:
                recommendations.append("Kelola tekanan darah Anda dengan baik.")
            if heart_disease == 1:
                recommendations.append("Ikuti rencana perawatan untuk kondisi jantung Anda.")
            if smoking_history_raw in ['current', 'former']:
                 recommendations.append("Pertimbangkan untuk berhenti merokok guna mengurangi risiko kesehatan secara keseluruhan.")

        elif risk_category == 'Sedang':
             recommendations.extend([
                "Pertahankan gaya hidup sehat.",
                "Pertimbangkan untuk meningkatkan aktivitas fisik Anda.",
                "Perhatikan pola makan Anda."
            ])
             if bmi > 25:
                recommendations.append("Pertimbangkan untuk menurunkan berat badan sedikit demi menjaga kesehatan jangka panjang.")
             if age > 45:
                recommendations.append("Lakukan pemeriksaan kesehatan secara rutin seiring bertambahnya usia.")

        else:
            recommendations.extend([
                "Pertahankan gaya hidup sehat Anda!",
                "Terus pantau kesehatan Anda secara berkala."
            ])
            if age > 60:
                recommendations.append("Meskipun risiko saat ini rendah, tetap perhatikan perubahan kesehatan seiring bertambahnya usia.")

        # --- Akhir Rekomendasi ---

        result = {
            'prediction_class': int(prediction_class),
            'risk_probability': risk_probability,
            'risk_percentage': risk_percentage,
            'risk_category': risk_category,
            'recommendations': recommendations
        }
        print(f"Prediction successful: {result}")
        return jsonify(result)

    except ValueError as ve: # Ini sekarang seharusnya jarang terpicu karena validasi
        print(f"Value Error during prediction: {ve}")
        print(traceback.format_exc())
        return jsonify({'error': f'Invalid input value: {ve}'}), 400
    except KeyError as ke: # Ini sekarang seharusnya jarang terpicu karena validasi
        print(f"Key Error during encoding: {ke}")
        print(traceback.format_exc())
        return jsonify({'error': f'Invalid categorical value: {ke}'}), 400
    except Exception as e:
        print(f"Error during prediction: {e}")
        print(traceback.format_exc())
        return jsonify({'error': f'An error occurred during prediction: {str(e)}'}), 500

# ... (sisa app.py tetap sama)

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)