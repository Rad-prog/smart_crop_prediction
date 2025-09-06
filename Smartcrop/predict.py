@app.route('/predict', methods=['POST'])
def predict():
    # Get all form values as strings first
    N = request.form.get('N', '').strip()
    P = request.form.get('P', '').strip()
    K = request.form.get('K', '').strip()
    temperature = request.form.get('temperature', '').strip()
    humidity = request.form.get('humidity', '').strip()
    ph = request.form.get('ph', '').strip()
    rainfall = request.form.get('rainfall', '').strip()

    # Check if any field is empty
    if not all([N, P, K, temperature, humidity, ph, rainfall]):
        return render_template('index.html', error="All fields are required and must be numbers!")

    try:
        # Convert to float
        N = float(N)
        P = float(P)
        K = float(K)
        temperature = float(temperature)
        humidity = float(humidity)
        ph = float(ph)
        rainfall = float(rainfall)
    except ValueError:
        return render_template('index.html', error="Please enter valid numeric values!")

    # Make prediction
    prediction_data = [[N, P, K, temperature, humidity, ph, rainfall]]
    prediction = RF.predict(prediction_data)
    predicted_crop = label_encoder.inverse_transform(prediction)[0]

    return render_template('result.html', predicted_crop=predicted_crop)
