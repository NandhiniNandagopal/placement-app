# app.py
from flask import Flask, request, jsonify
import pandas as pd
import pickle

# Load pickle
with open('placementmodel.pkl', 'rb') as f:
    data = pickle.load(f)

model = data['model']
le_intern = data['le_intern']
le_place = data['le_place']
features = data['features']

app = Flask(__name__)

@app.route('/')
def home():
    return "Placement Prediction API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_json = request.get_json()
        
        # Convert internship input to encoder value
        internship_raw = input_json.get('Internship_Experience', '').capitalize()
        internship_val = le_intern.transform([internship_raw])[0]

        # Build DataFrame
        user_data = pd.DataFrame([[
            input_json.get('IQ'),
            input_json.get('Prev_Sem_Result'),
            input_json.get('CGPA'),
            input_json.get('Academic_Performance'),
            internship_val,
            input_json.get('Extra_Curricular_Score'),
            input_json.get('Communication_Skills'),
            input_json.get('Projects_Completed')
        ]], columns=features)

        pred = model.predict(user_data)[0]
        pred_label = le_place.inverse_transform([pred])[0]

        return jsonify({'Predicted_Placement': pred_label})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
