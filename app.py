from flask import Flask, render_template, request, redirect, url_for
import pickle

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('minmaxscaler.pkl', 'rb'))

# Crop mapping
crop_dict = {
    'rice': 1,
    'maize': 2,
    'chickpea': 3,
    'kidneybeans': 4,
    'pigeonpeas': 5,
    'mothbeans': 6,
    'mungbean': 7,
    'blackgram': 8,
    'lentil': 9,
    'pomegranate': 10,
    'banana': 11,
    'mango': 12,
    'grapes': 13,
    'watermelon': 14,
    'muskmelon': 15,
    'apple': 16,
    'orange': 17,
    'papaya': 18,
    'coconut': 19,
    'cotton': 20,
    'jute': 21,
    'coffee': 22
}


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            # Collect form input
            form_data = request.form.to_dict()

            input_data = [
                float(form_data['Nitrogen']),
                float(form_data['Phosphorus']),
                float(form_data['Potassium']),
                float(form_data['Temperature']),
                float(form_data['Humidity']),
                float(form_data['pH']),
                float(form_data['Rainfall'])
            ]

            # Scale input
            input_scaled = scaler.transform([input_data])

            # Predict (returns number)
            val = model.predict(input_scaled)[0]

            # Map number back to crop name
            prediction = next((key for key, value in crop_dict.items() if value == val), "Unknown")

        except Exception as e:
            prediction = f"Error: {e}"

        # Redirect with query params (so refresh clears)
        return redirect(url_for("home", result=prediction, **form_data))

    # For GET request (page load / refresh)
    prediction = request.args.get("result")
    form_data = request.args.to_dict()
    form_data.pop("result", None)  # remove result from form_data

    return render_template("index.html", prediction=prediction, form_data=form_data)


if __name__ == '__main__':
    app.run(debug=True)
