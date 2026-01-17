Bike Sharing Demand Prediction

This project is a full-stack application that predicts the demand for bike-sharing at different stations across London. Users can select a date and time, and the system provides predictions for the top stations based on weather, time, and historical ride data.

Project Structure

Backend (Flask)

BikeShareAnalyzer.py: Loads, processes, and models data using XGBoost.

api_server.py: Flask app serving the prediction API.

Data inputs:

1. Journey Data/: Folder of historical ride logs

2. London_Weather_Data.csv & London_Weather_Data_2.csv: Historical weather records

3. London stations.kml: Geographic location of stations

4. LondonBoroughs.geojson: Boundary map of London

5. 1 Monitoring locations.csv: Monitoring stations for pollutants

Frontend (React)

1. Users select a date and time.

2. The app sends the request to the Flask API.

3. Map + table display predicted station-level demand with weather overlays.

Features

1. Demand Forecasting: Predicts hourly bike demand for any station.

2. Weather-Driven Prediction: Incorporates temperature, wind speed, and humidity.

3. Time Features: Accounts for hour, weekday, weekend, rush hour.

4. Interactive Map: Renders station locations and demand using Leaflet/Folium.

5. Top Station Ranking: Ranks stations by predicted demand.

Model

1. XGBoost Regressor (with log-transformed ride count).

2. One-hot encoding for stations ensures station-specific modeling.

3. Cross-validation via time-series split.

Setup Instructions

Backend (Flask)

# python3 api_server.py

Front-End (React)

# cd bike-share-frontend
# npm install
# npm start

How It Works

1. User selects a datetime (e.g. 2025-06-16 18:00:00).

2. Frontend sends this to /api/station-prediction.

3. Flask API calls predict_station_hour() for each station.

Each station's demand is predicted using:

1. Weather at the closest timestamp.

2. Time features (hour, weekday, rush hour).

3. Station-specific one-hot encoding.

4. Returns top 20 stations ranked by demand.

