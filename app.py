import joblib
import numpy as np
import pandas as pd
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

interpreter = Interpreter(model_path='artifacts/best_crop_model.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
preprocessor = joblib.load('artifacts/preprocessor.pkl')
label_encoder = joblib.load('artifacts/label_encoder.pkl')

CROP_METADATA = {
    'rice': ('Kharif (Monsoon)', 'Requires standing water, high humidity (>80%), and clay/alluvial retention.'),
    'maize': ('Kharif / Rabi', 'Versatile cereal crop; needs well-drained loamy soil and moderate rainfall.'),
    'chickpea': ('Rabi (Winter)', 'Cool, dry climate crop; fixes atmospheric nitrogen into soil.'),
    'kidneybeans': ('Kharif / Spring', 'Prefers cool temperatures and well-drained loamy soils.'),
    'pigeonpeas': ('Kharif (Monsoon)', 'Drought-tolerant pulse suited for black and red soils.'),
    'mothbeans': ('Kharif (Arid)', 'Highly drought-resistant; thrives in sandy soils with low rainfall.'),
    'mungbean': ('Kharif / Zaid', 'Short-duration pulse; ideal for summer/monsoon crop rotation.'),
    'blackgram': ('Kharif / Rabi', 'Thrives in moisture-retentive black or clay soils.'),
    'lentil': ('Rabi (Winter)', 'Cold-tolerant winter pulse; requires minimal irrigation.'),
    'pomegranate': ('Perennial (Horticulture)', 'Semi-arid fruit crop; tolerates slightly alkaline soils.'),
    'banana': ('Perennial (Tropical)', 'Heavy feeder requiring high potassium (K), warmth, and moisture.'),
    'mango': ('Perennial (Summer Harvest)', 'Deep-rooted tropical tree; flowers in winter, harvests in summer.'),
    'grapes': ('Perennial (Spring/Summer)', 'Requires dry weather during fruiting and well-drained sandy/red loam.'),
    'watermelon': ('Zaid (Summer)', 'Warm-season cucurbit; thrives in sandy riverbeds and warm temps.'),
    'muskmelon': ('Zaid (Summer)', 'Needs hot, dry conditions and well-drained sandy loam.'),
    'apple': ('Perennial (Temperate)', 'Requires winter chilling hours and high phosphorus/potassium.'),
    'orange': ('Perennial (Winter Harvest)', 'Sub-tropical citrus; prefers well-drained loamy soils.'),
    'papaya': ('Perennial (Year-round)', 'Frost-sensitive tropical crop; needs well-drained alluvial/loamy soil.'),
    'coconut': ('Perennial (Coastal/Tropical)', 'High humidity and sandy/alluvial coastal soils.'),
    'cotton': ('Kharif (Monsoon)', 'Deep black regur soil specialist; needs high nitrogen and warm days.'),
    'jute': ('Kharif (Monsoon)', 'Requires hot, humid climate with heavy monsoon rainfall (>150 mm).'),
    'coffee': ('Perennial (Plantation)', 'Shade-grown hill crop preferring slightly acidic red/loamy soils.'),
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Construct DataFrame matching training columns
        input_df = pd.DataFrame([{
            'soil_type': str(data['soil_type']),
            'N': float(data['N']),
            'P': float(data['P']),
            'K': float(data['K']),
            'temperature': float(data['temperature']),
            'humidity': float(data['humidity']),
            'ph': float(data['ph']),
            'rainfall': float(data['rainfall'])
        }])

        # Preprocess and predict
        processed = preprocessor.transform(input_df)
        input_data = processed.astype(np.float32)
        if hasattr(input_data, "toarray"):
            input_data = input_data.toarray()
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        probabilities = interpreter.get_tensor(output_details[0]["index"])[0]

        # Extract top 5 predictions
        top_indices = np.argsort(probabilities)[::-1][:5]
        results = []

        for idx in top_indices:
            crop_name = label_encoder.inverse_transform([idx])[0]
            confidence = round(float(probabilities[idx]) * 100, 2)
            season, notes = CROP_METADATA.get(
                crop_name,
                ('General Season', 'Suitable for entered soil and climate parameters.')
            )
            results.append({
                'crop': crop_name.capitalize(),
                'confidence': confidence,
                'season': season,
                'notes': notes
            })

        return jsonify({'status': 'success', 'predictions': results})

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)