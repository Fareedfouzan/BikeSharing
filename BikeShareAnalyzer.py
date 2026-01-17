import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from fuzzywuzzy import process
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
import xgboost as xgb
from datetime import datetime, timedelta
from lxml import etree
from shapely.geometry import Point, shape, mapping
from shapely.ops import transform
import sys
import pyproj 
import folium
from folium.plugins import HeatMap,MarkerCluster

class BikeShareAnalyzer:
    def __init__(self, journey_folder, weather_file, stations_file, london_boundary_file, monitoring_file, weather_file_2=None):
        self.journey_folder = journey_folder
        self.weather_file = weather_file
        self.weather_file_2 = weather_file_2
        self.stations_file = stations_file
        self.london_boundary_file = london_boundary_file
        self.monitoring_file = monitoring_file
        self.journey_df = None
        self.weather_df = None
        self.stations_gdf = None
        self.london_gdf = None
        self.station_name_to_code = {}
        self.stations = self.load_stations()
        
    def load_journey_data(self, chunk_size=10000):
        """Load journey data in chunks to manage memory"""
        dfs = []
        for file in os.listdir(self.journey_folder):
            if file.endswith('.csv'):
                file_path = os.path.join(self.journey_folder, file)
                for chunk in pd.read_csv(file_path, chunksize=chunk_size, encoding="utf-8"):
                    dfs.append(chunk)
        
        self.journey_df = pd.concat(dfs, ignore_index=True)
        self._preprocess_journey_data()
        
    def _preprocess_journey_data(self):
        """Clean and preprocess journey data"""
        self.journey_df['Start date'] = pd.to_datetime(self.journey_df['Start date'])
        self.journey_df['hour'] = self.journey_df['Start date'].dt.hour
        self.journey_df['day_of_week'] = self.journey_df['Start date'].dt.dayofweek
        self.journey_df['month'] = self.journey_df['Start date'].dt.month
        
        # Calculate hourly ride counts
        self.journey_df['datetime_hourly'] = self.journey_df['Start date'].dt.floor('h')
        ride_counts = self.journey_df.groupby('datetime_hourly').size().reset_index(name='ride_count')
        self.journey_df = self.journey_df.merge(ride_counts, on='datetime_hourly')
        
    def load_weather_data(self, merge_weather=False):
        def _load_and_clean_weather(file):
            df = pd.read_csv(file, parse_dates=['datetime'])
            df.columns = df.columns.str.strip().str.lower()
            return df

        if merge_weather and self.weather_file_2:
            df1 = _load_and_clean_weather(self.weather_file)
            df2 = _load_and_clean_weather(self.weather_file_2)

            # Merge on datetime (outer merge to keep all records)
            merged = pd.merge(df1, df2, on='datetime', how='outer', suffixes=('_1', '_2'))

            self.weather_df = pd.DataFrame()
            self.weather_df['datetime'] = merged['datetime']

            for col in ['temp', 'humidity', 'windspeed']:
                col1 = f'{col}_1'
                col2 = f'{col}_2'
                if col1 in merged.columns and col2 in merged.columns:
                    self.weather_df[col] = merged[col1].combine_first(merged[col2])
                elif col1 in merged.columns:
                    self.weather_df[col] = merged[col1]
                elif col2 in merged.columns:
                    self.weather_df[col] = merged[col2]

            self.weather_df.sort_values('datetime', inplace=True)
            self.weather_df.set_index('datetime', inplace=True)
            self.weather_df.interpolate(method='time', inplace=True)
            self.weather_df.reset_index(inplace=True)

        else:
            self.weather_df = pd.read_csv(self.weather_file, parse_dates=['datetime'])
            self.weather_df.columns = self.weather_df.columns.str.strip().str.lower()
            self.weather_df.set_index('datetime', inplace=True)
            self.weather_df.interpolate(method='time', inplace=True)
            self.weather_df.reset_index(inplace=True)


            
    def analyze_temporal_patterns(self):
        """Analyze temporal patterns in bike usage"""
        hourly_demand = self.journey_df.groupby('hour').size()
        daily_demand = self.journey_df.groupby('day_of_week').size()
        monthly_demand = self.journey_df.groupby('month').size()
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
        
        # Hourly patterns
        sns.barplot(x=hourly_demand.index, y=hourly_demand.values, ax=ax1)
        ax1.set_title('Hourly Demand Pattern')
        ax1.set_xlabel('Hour of Day')
        
        # Daily patterns
        sns.barplot(x=daily_demand.index, y=daily_demand.values, ax=ax2)
        ax2.set_title('Daily Demand Pattern')
        ax2.set_xlabel('Day of Week')
        
        # Monthly patterns
        sns.barplot(x=monthly_demand.index, y=monthly_demand.values, ax=ax3)
        ax3.set_title('Monthly Demand Pattern')
        ax3.set_xlabel('Month')
        
        plt.tight_layout()
        return fig
    
    def prepare_prediction_features(self, station_cluster_size=5):
        """Prepare features for demand prediction"""
        merged_data = pd.merge_asof(
            self.journey_df.sort_values('Start date'),
            self.weather_df.sort_values('datetime'),
            left_on='Start date',
            right_on='datetime',
            tolerance=pd.Timedelta('1h')
        )

        merged_data['is_weekend'] = merged_data['day_of_week'].isin([5, 6]).astype(int)
        merged_data['is_rush_hour'] = merged_data['hour'].isin([8, 9, 17, 18]).astype(int)

        # Create mapping for all known stations, not just those in journey data
        all_station_names = [s['name'] for s in self.stations]
        station_codes = pd.Series(all_station_names).astype('category').cat.codes
        self.station_name_to_code = {
            name.lower(): code for name, code in zip(all_station_names, station_codes)
        }

        merged_data['station_name'] = merged_data['Start station'].str.lower().map(self.station_name_to_code)

        merged_data.sort_values(['Start station', 'Start date'], inplace=True)
        merged_data['prev_hour_count'] = merged_data.groupby('Start station')['ride_count'].shift(1).fillna(0)

        return merged_data
    
    def train_prediction_model(self, features_df, target_col='ride_count'):
        """Train XGBoost model for demand prediction"""
        feature_cols = ['hour', 'day_of_week', 'month', 'is_weekend', 
                        'is_rush_hour', 'temp', 'humidity', 'windspeed', 'station_name', 'prev_hour_count']

        for col in feature_cols:
            if col not in features_df.columns:
                features_df[col] = 0

        X = features_df[feature_cols]
        y = np.log1p(features_df[target_col])  # log(1 + ride_count)

        tscv = TimeSeriesSplit(n_splits=5, test_size=int(len(X) / 10))

        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=200,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )

        cv_scores = []
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            predictions = np.expm1(predictions)  # convert back
            actuals = np.expm1(y_test)

            cv_scores.append({
                'r2': r2_score(actuals, predictions),
                'rmse': np.sqrt(mean_squared_error(actuals, predictions))
            })

        return model, cv_scores
    
    
    def perform_linear_regression(self):
        """Perform linear regression on all numeric weather variables over time, after outlier removal."""
        def remove_outliers_iqr(df, columns, factor=1.5):
            for col in columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - factor * IQR
                upper = Q3 + factor * IQR
                df = df[(df[col] >= lower) & (df[col] <= upper)]
            return df

        self.weather_df["datetime_numeric"] = self.weather_df["datetime"].view(np.int64) / 10**9
        numeric_cols = self.weather_df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != "datetime_numeric"]
        self.weather_df = remove_outliers_iqr(self.weather_df, numeric_cols)

        X = self.weather_df["datetime_numeric"].values.reshape(-1, 1)
        for col in numeric_cols:
            y = self.weather_df[col]
            lin_reg = LinearRegression()
            lin_reg.fit(X, y)
            y_pred = lin_reg.predict(X)
            r2 = r2_score(y, y_pred)
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            print(f"{col} - Linear Regression: R² = {r2:.3f}, RMSE = {rmse:.3f}")
            plt.figure(figsize=(10, 6))
            plt.scatter(self.weather_df["datetime"], y, label="Actual Data", alpha=0.5)
            plt.plot(self.weather_df["datetime"], y_pred, color="red", label="Linear Regression")
            plt.xlabel("Datetime")
            plt.ylabel(col.capitalize())
            plt.legend()
            plt.title(f"Linear Regression on {col.capitalize()} Over Time")
            plt.show()
    
    def plot_geospatial_data(self):
        """Plot journey CSV station locations using partial match with monitoring locations CSV."""
        try:
            london_gdf = gpd.read_file(self.london_boundary_file)
            monitoring_df = pd.read_csv("1 Monitoring locations.csv")
            monitoring_df['Location description'] = monitoring_df['Location description'].astype(str)

            journey_stations = pd.concat([
                self.journey_df['Start station'].dropna(),
                self.journey_df['End station'].dropna()
            ]).unique()

            matched_stations = []
            for station in journey_stations:
                station_lower = station.lower()
                for _, row in monitoring_df.iterrows():
                    desc_lower = row['Location description'].lower()
                    # Partial match: any word from station in description
                    if any(word in desc_lower for word in station_lower.split()):
                        matched_stations.append({
                            'station_name': row['Location description'],
                            'latitude': row['Latitude'],
                            'longitude': row['Longitude']
                        })

            if not matched_stations:
                print("No journey stations matched with monitoring locations.")
                return

            stations_gdf = gpd.GeoDataFrame(
                matched_stations,
                geometry=gpd.points_from_xy(
                    [s['longitude'] for s in matched_stations],
                    [s['latitude'] for s in matched_stations]
                ),
                crs="EPSG:4326"
            )

            fig, ax = plt.subplots(figsize=(14, 8))
            london_gdf.plot(ax=ax, color='lightgray', edgecolor='black', alpha=0.5)
            stations_gdf.plot(ax=ax, marker='o', color='red', markersize=50, alpha=0.7, label="Journey CSV Stations")

            plt.title('Journey CSV Bike Stations and London Boroughs')
            plt.xlabel('Longitude')
            plt.ylabel('Latitude')
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.show()

        except Exception as e:
            print(f"Error in plot_geospatial_data: {e}")
            import traceback
            traceback.print_exc()
        
    def load_stations(self):
        """Load bike station locations from KML file."""
        stations = []
        try:
            with open(self.stations_file, 'r', encoding='utf-8') as f:
                doc = etree.parse(f)
                root = doc.getroot()

                ns = {'kml': 'http://www.opengis.net/kml/2.2'}

                for placemark in root.findall('.//kml:Placemark', ns):
                    name = placemark.find('kml:name', ns).text
                    coords = placemark.find('.//kml:coordinates', ns).text.strip()
                    lon, lat, _ = map(float, coords.split(','))

                    stations.append({'name': name, 'latitude': lat, 'longitude': lon})
        except Exception as e:
            print(f"Error loading stations: {e}")
        
        return stations

    def plot_bike_station_correlation_heatmap(self):
        """Generate a correlation heatmap of bike share station data."""
        try:
            if not self.stations:
                raise ValueError("No bike station data found!")

            # Assuming self.stations is a list of dictionaries with numerical data
            # Convert the stations data to a pandas DataFrame
            stations_df = pd.DataFrame(self.stations)

            # If there's no numerical data, or missing data, handle accordingly
            numeric_data = stations_df.select_dtypes(include=['number'])

            if numeric_data.empty:
                raise ValueError("No numerical data available for correlation heatmap!")

            # Calculate the correlation matrix
            correlation_matrix = numeric_data.corr()

            # Create a correlation heatmap
            plt.figure(figsize=(10, 8))
            sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)

            # Set title and show the plot
            plt.title('Correlation Heatmap of Bike Station Data')
            plt.show()

        except Exception as e:
            print(f"Error in plot_bike_station_correlation_heatmap: {e}")
            import traceback
            traceback.print_exc()
    
    
    def generate_station_demand_map(self, date_str):
        """Generate a Folium map showing bike station demand on a specific date."""
        date = pd.to_datetime(date_str)
        daily_data = self.journey_df[self.journey_df['Start date'].dt.date == date.date()]

        if daily_data.empty:
            print(f"No data available for {date_str}")
            return None

        m = folium.Map(location=[51.5074, -0.1278], zoom_start=11)
        marker_cluster = MarkerCluster().add_to(m)

        # Get start station coordinates by merging with station data
        stations_df = pd.DataFrame(self.stations)
        merged = pd.merge(
            daily_data,
            stations_df,
            left_on='Start station',
            right_on='name',
            how='inner'
        )

        for _, row in merged.iterrows():
            folium.Marker(
                location=[row['latitude'], row['longitude']],
                popup=f"{row['Start station']} - {row['ride_count']} rides",
                icon=folium.Icon(color='blue', icon='bicycle', prefix='fa')
            ).add_to(marker_cluster)

        return m
    
    def predict_station_hour(self, station_name, date_str):
        try:
            dt = pd.to_datetime(date_str)
            station = next((s for s in self.stations if s['name'].lower() == station_name.lower()), None) 
            if station is None:
                return None

            weather_df = self.weather_df.copy()
            weather_df['timedelta'] = (weather_df['datetime'] - dt).abs()
            closest_weather = weather_df.loc[weather_df['timedelta'].idxmin()]

            temp = closest_weather['temp']
            humidity = closest_weather['humidity']
            windspeed = closest_weather['windspeed']

            hour = dt.hour
            day_of_week = dt.weekday()
            month = dt.month
            is_weekend = 1 if day_of_week in [5, 6] else 0
            is_rush_hour = 1 if hour in [8, 9, 17, 18] else 0
            station_code = self.station_name_to_code.get(station_name.lower())
            if station_code is None:
                print(f"[WARN] Station '{station_name}' not found in station_name_to_code mapping.")
                return None

            input_df = pd.DataFrame([{
                'hour': hour,
                'day_of_week': day_of_week,
                'month': month,
                'is_weekend': is_weekend,
                'is_rush_hour': is_rush_hour,
                'temp': temp,
                'humidity': humidity,
                'windspeed': windspeed,
                'station_name': station_code,
                'prev_hour_count': 0  # default for now
            }])

            demand_prediction = self.model.predict(input_df)
            demand_prediction = np.expm1(demand_prediction)

            return {
                'temp': float(temp),
                'humidity': float(humidity),
                'windspeed': float(windspeed),
                'demand_prediction': float(demand_prediction),
                'lat': station.get('lat') or station.get('latitude'),
                'lon': station.get('lon') or station.get('longitude')
            }
        except Exception as e:
            print(f"Prediction error for {station_name} on {date_str}: {e}")
            return None

                
def main():
    analyzer = BikeShareAnalyzer(
        journey_folder="Journey Data",
        weather_file="London_Weather_Data.csv",
        weather_file_2="London_Weather_Data_2.csv",
        stations_file="London stations.kml",
        london_boundary_file="LondonBoroughs.geojson",
        monitoring_file="1 Monitoring locations.csv" 
    )

    # Load and analyze data
    analyzer.load_journey_data()
    analyzer.load_weather_data(merge_weather=True)
    
    # Generate temporal analysis
    temporal_fig = analyzer.analyze_temporal_patterns()
    temporal_fig.savefig('temporal_patterns.png')

    xgb.plot_importance(model)
    plt.show()
    
    # Prepare features and train model
    features_df = analyzer.prepare_prediction_features()
    
    # Debug: Print available columns
    print("Available columns:", features_df.columns.tolist())
    
    model, cv_scores = analyzer.train_prediction_model(features_df)
    
    print("Cross-validation scores:")
    for i, scores in enumerate(cv_scores, 1):
        print(f"Fold {i}: R² = {scores['r2']:.3f}, RMSE = {scores['rmse']:.3f}")
    
    # Perform linear regression on weather data
    analyzer.perform_linear_regression()
    
    # Plot geospatial data - with improved error handling
    try:
        analyzer.plot_geospatial_data()
    except Exception as e:
        print(f"Error in geospatial plotting: {e}")
        import traceback
        traceback.print_exc()
    
    # Plot bike station heatmap
    analyzer.plot_bike_station_correlation_heatmap()


if __name__ == "__main__":
    main()
