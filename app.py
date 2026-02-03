from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model
model = joblib.load("best_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        data = {
            "start_area": request.form["start_area"],
            "end_area": request.form["end_area"],
            "distance_km": float(request.form["distance_km"]),
            "time_of_day": request.form["time_of_day"],
            "day_of_week": request.form["day_of_week"],
            "weather_condition": request.form["weather_condition"],
            "traffic_density_level": request.form["traffic_density_level"],
            "road_type": request.form["road_type"],
            "average_speed_kmph": float(request.form["average_speed_kmph"])
        }

        df = pd.DataFrame([data])

        prediction = round(model.predict(df)[0], 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
