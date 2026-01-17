from flask import Flask, request, jsonify
from flask_cors import CORS
from BikeShareAnalyzer import BikeShareAnalyzer

app = Flask(__name__)
CORS(app)# Allow CORS for React app

# Initialize analyzer (adjust file paths as needed)
analyzer = BikeShareAnalyzer(
    journey_folder="Journey Data",
    weather_file="London_Weather_Data.csv",
    stations_file="London stations.kml",
    london_boundary_file="LondonBoroughs.geojson",
    monitoring_file="1 Monitoring locations.csv"
)
analyzer.load_journey_data()
analyzer.load_weather_data()
features_df = analyzer.prepare_prediction_features()
analyzer.model, _ = analyzer.train_prediction_model(features_df)

@app.route('/')
def home():
    return "Bike Share API is running."

@app.route('/api/station-prediction', methods=['GET'])
def station_prediction():
    datetime_str = request.args.get('datetime')
    if not datetime_str:
        return jsonify({"error": "Missing datetime parameter"}), 400

    results = []
    for station in analyzer.stations:
        try:
            pred = analyzer.predict_station_hour(station['name'], datetime_str)
            if pred:
                # Bucket demand level
                demand = pred['demand_prediction']
                if demand > 900:
                    bucket = 'Very High'
                elif 600 < demand <= 900:
                    bucket = 'High'
                elif 300 < demand <= 600:
                    bucket = 'Moderate'
                else:
                    bucket = 'Low'

                results.append({
                    "station": station['name'],
                    "lat": pred.get('lat'),
                    "lon": pred.get('lon'),
                    "temp": pred.get('temp'),
                    "humidity": pred.get('humidity'),
                    "windspeed": pred.get('windspeed'),
                    "demand": round(demand, 2),
                    "bucket": bucket
                })
        except Exception as e:
            print(f"Prediction error for {station['name']} on {datetime_str}: {e}")

    if not results:
        return jsonify({"error": "No predictions available for given time."}), 500

    # Sort from highest to lowest demand
    results_sorted = sorted(results, key=lambda x: x['demand'])

    return jsonify({
        "datetime": datetime_str,
        "results": results_sorted[:20]
    })

if __name__ == '__main__':
    app.run(port=5000, debug=True)
    
 