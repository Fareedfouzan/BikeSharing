import React, { useState } from "react";
import DatePicker from "react-datepicker";
import "react-datepicker/dist/react-datepicker.css";
import axios from "axios";
import { MapContainer, TileLayer, Marker, Popup, CircleMarker } from "react-leaflet";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

function App() {
  const [selectedDate, setSelectedDate] = useState(new Date());
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [activeBuckets, setActiveBuckets] = useState(["Very High", "High", "Moderate", "Low"]);

  const handlePredict = async () => {
    setLoading(true);
    setResults([]);
    try {
      const dateStr = selectedDate.toISOString().slice(0, 19).replace("T", " ");
      const response = await axios.get("http://localhost:3000/api/station-prediction", {
        params: { datetime: dateStr },
      });

      if (response.data && response.data.results) {
        setResults(response.data.results);
      } else {
        alert("No results returned from server.");
      }
    } catch (error) {
      alert("Error fetching prediction: " + error.message);
    }
    setLoading(false);
  };

  // Fix leaflet marker icon issue
  delete L.Icon.Default.prototype._getIconUrl;
  L.Icon.Default.mergeOptions({
    iconRetinaUrl: require("leaflet/dist/images/marker-icon-2x.png"),
    iconUrl: require("leaflet/dist/images/marker-icon.png"),
    shadowUrl: require("leaflet/dist/images/marker-shadow.png"),
  });

  const getColor = (bucket) => {
    switch (bucket) {
      case "Very High":
        return "red";
      case "High":
        return "orange";
      case "Moderate":
        return "yellow";
      case "Low":
        return "green";
      default:
        return "gray";
    }
  };

  const toggleBucket = (bucket) => {
    setActiveBuckets((prev) =>
      prev.includes(bucket) ? prev.filter((b) => b !== bucket) : [...prev, bucket]
    );
  };

  const getWeatherEmoji = ({ temp, windspeed, humidity }) => {
    if (temp < 5) return "❄️";
    if (humidity > 80) return "💧";
    if (windspeed > 10) return "🌬️";
    if (temp > 25) return "☀️";
    return "⛅";
  };

  const groupedResults = results.reduce((acc, station) => {
    const bucket = station.bucket || "Unknown";
    if (!acc[bucket]) acc[bucket] = [];
    acc[bucket].push(station);
    return acc;
  }, {});

  return (
    <div style={{ maxWidth: 800, margin: "40px auto", fontFamily: "sans-serif" }}>
      <h2>Bike Share Prediction for {selectedDate.toLocaleString()}</h2>
      <div style={{ marginBottom: 20 }}>
        <label>Select Date & Time:</label>
        <DatePicker
          selected={selectedDate}
          onChange={(date) => setSelectedDate(date)}
          dateFormat="yyyy-MM-dd"
          showTimeSelect
          timeFormat="HH:mm"
          timeIntervals={60}
          timeCaption="Time"
        />
        <button onClick={handlePredict} style={{ marginLeft: 20 }}>Predict</button>
      </div>

      <div style={{ marginBottom: 10 }}>
        {["Very High", "High", "Moderate", "Low"].map((bucket) => (
          <button
            key={bucket}
            onClick={() => toggleBucket(bucket)}
            style={{
              marginRight: 10,
              backgroundColor: activeBuckets.includes(bucket) ? getColor(bucket) : "#ccc",
              color: "white",
              border: "none",
              padding: "6px 12px",
              borderRadius: "6px",
              cursor: "pointer",
            }}
          >
            {bucket}
          </button>
        ))}
      </div>

      {loading && <div>Loading...</div>}

      {!loading && results.length > 0 && (
        <>
          {Object.entries(groupedResults)
            .filter(([bucket]) => activeBuckets.includes(bucket))
            .map(([bucket, stations], idx) => (
              <div key={idx} style={{ marginBottom: 30 }}>
                <h3 style={{ color: getColor(bucket) }}>
                  {bucket} Demand ({stations.length} stations)
                </h3>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "20px" }}>
                  {stations.map((row, i) => (
                    <div
                      key={i}
                      style={{
                        border: `2px solid ${getColor(row.bucket)}`,
                        padding: "12px",
                        borderRadius: "8px",
                        minWidth: "200px",
                        boxShadow: "0 2px 6px rgba(0,0,0,0.1)",
                      }}
                    >
                      <h4>{row.station}</h4>
                      <p><b>Demand:</b> {row.demand}</p>
                      <p><b>Temp:</b> {row.temp}°C</p>
                      <p><b>Humidity:</b> {row.humidity}%</p>
                      <p><b>Wind:</b> {row.windspeed} m/s</p>
                    </div>
                  ))}
                </div>
              </div>
            ))}

          <div style={{ height: 400 }}>
            <MapContainer
              center={[51.5074, -0.1278]}
              zoom={12}
              style={{ height: "100%", width: "100%" }}
            >
              <TileLayer
                url="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
                attribution='&copy; <a href="https://carto.com/attributions">CARTO</a>'
              />
              {results
                .filter((row) => activeBuckets.includes(row.bucket))
                .map((row, idx) =>
                  row.lat && row.lon ? (
                    <CircleMarker
                      key={idx}
                      center={[row.lat, row.lon]}
                      radius={Math.min(10 + row.demand / 200, 25)}
                      color={getColor(row.bucket)}
                      fillOpacity={0.8}
                    >
                      <Popup>
                        <b>{row.station}</b><br />
                        Demand: {row.demand}<br />
                        Bucket: {row.bucket}<br />
                        Temp: {row.temp}°C {getWeatherEmoji(row)}<br />
                        Humidity: {row.humidity}%
                      </Popup>
                    </CircleMarker>
                  ) : null
                )}
            </MapContainer>
          </div>
        </>
      )}
    </div>
  );
}

export default App;

