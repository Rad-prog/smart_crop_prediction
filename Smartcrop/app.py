from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics

app = Flask(__name__)

# ----------------------- ROUTES -----------------------

@app.route('/')
def open_page():
    return render_template('home.html')

@app.route('/index')
def home():
    return render_template('index.html')

@app.route('/feedback')
def feedback():
    return render_template('feedback.html')

@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    name = request.form.get('name')
    email = request.form.get('email')
    rating = request.form.get('rating')
    comments = request.form.get('comments')

    print(f"Feedback received: Name={name}, Email={email}, Rating={rating}, Comments={comments}")

    return redirect(url_for('thank_you'))

@app.route('/thank_you')
def thank_you():
    return render_template('thank_you.html')

# ----------------------- PREDICTION -----------------------

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Load dataset
        data = pd.read_csv('Crop.csv')

        # Encode labels
        label1 = data.iloc[:, 7]
        label_encoder = LabelEncoder()
        encoded_crops = label_encoder.fit_transform(label1)

        # Features and target
        X = data.iloc[:, 0:7]
        y = encoded_crops

        # Train-test split
        X_train1, X_test, y_train1, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
        X_train, X_val, y_train, y_val = train_test_split(X_train1, y_train1, test_size=0.2, random_state=2022)

        # Train Random Forest
        RF = RandomForestClassifier()
        RF.fit(X_train, y_train)

        # Collect input values safely
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        prediction_data = [[N, P, K, temperature, humidity, ph, rainfall]]
        prediction = RF.predict(prediction_data)
        predicted_crop = label_encoder.inverse_transform(prediction)[0]

        return render_template('result.html', predicted_crop=predicted_crop)

    except ValueError as ve:
        # Catch conversion errors if user enters invalid numbers
        return render_template('index.html', error="Please enter valid numeric values.")

    except Exception as e:
        # Catch all other errors
        return render_template('index.html', error=f"An error occurred: {str(e)}")

# ----------------------- RUN APP -----------------------

if __name__ == '__main__':
    app.run(debug=True)
