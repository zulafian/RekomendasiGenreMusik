from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Membuka model Machine Learning
model = joblib.load('model_genre_musik.pkl')

# Fitur yang digunakan model
fitur = [
    'danceability',
    'energy',
    'loudness',
    'speechiness',
    'acousticness',
    'instrumentalness',
    'liveness',
    'valence',
    'tempo'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = [
            float(request.form['danceability']),
            float(request.form['energy']),
            float(request.form['loudness']),
            float(request.form['speechiness']),
            float(request.form['acousticness']),
            float(request.form['instrumentalness']),
            float(request.form['liveness']),
            float(request.form['valence']),
            float(request.form['tempo'])
        ]

        df = pd.DataFrame([data], columns=fitur)

        hasil = model.predict(df)

        return render_template(
            'index.html',
            hasil=str(hasil[0])
        )

    except Exception as e:
        return render_template(
            'index.html',
            error=str(e)
        )

if __name__ == '__main__':
    app.run(debug=True)
