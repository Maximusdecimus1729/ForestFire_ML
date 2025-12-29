import pickle
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler




application = Flask(__name__)
app = application


ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
standerd_scaler = pickle.load(open('models/scaler.pkl', 'rb'))


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'POST':
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))
        
        
        
        
        # Create input array for prediction
        input_data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
        
        # Scale the input data
        input_scaled = standerd_scaler.transform(input_data)
        
        # Make prediction
        prediction = ridge_model.predict(input_scaled)
        
        return render_template('home.html', result=round(prediction[0], 2))

    else:
        # Get form data
        return render_template('home.html')


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)