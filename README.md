# ☀️ SolarGuard AI – Intelligent Solar Panel Efficiency Tracker

A beginner-friendly AI-powered web application that monitors solar panel efficiency and detects issues like dust, shading, or temperature changes that reduce power output.

---

## 📁 Project Structure

```
SolarGuard-AI/
│
├── dataset.csv          # Training data (temperature, irradiance, humidity → efficiency)
├── model.py             # ML model training & prediction logic
├── app.py               # Flask web server
├── templates/
│   └── index.html       # Frontend dashboard
├── static/
│   └── style.css        # Solar-themed dark green UI styles
└── README.md            # This file
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install flask scikit-learn pandas numpy
```

### 2. Run the app

```bash
cd SolarGuard-AI
python app.py
```

### 3. Open your browser

```
http://localhost:5000
```

---

## 🤖 How It Works

| Step | Description |
|------|-------------|
| **Data** | `dataset.csv` contains sensor readings (temperature, irradiance, humidity) paired with real-world efficiency values |
| **Model** | A **Random Forest Regressor** from scikit-learn is trained on this data at startup |
| **API** | Flask exposes a `/predict` endpoint that accepts sensor values and returns predictions |
| **UI** | The dashboard sends sensor readings, displays the predicted efficiency via an animated ring gauge, and updates the live chart |

---

## 🌡️ Input Fields

| Field | Unit | Typical Range |
|-------|------|---------------|
| Temperature | °C | 10 – 60 |
| Solar Irradiance | W/m² | 200 – 1200 |
| Humidity | % | 20 – 80 |

---

## 📊 Output

- **Estimated Efficiency (%)** – ML model prediction
- **Status** – Excellent / Normal / Slight Drop / Efficiency Drop Detected / Critical
- **Suggestions** – Actionable tips (clean panels, check shading, inspect wiring, etc.)
- **Live Chart** – Predicted vs Ideal efficiency over time

---

## 🛠️ Tech Stack

- **Backend**: Python, Flask, scikit-learn, pandas
- **Frontend**: HTML5, CSS3, JavaScript, Chart.js
- **Fonts**: Orbitron (display) + DM Sans (body) via Google Fonts

---

## 💡 Extending the Project

- Add a database (SQLite / PostgreSQL) to log historical readings
- Connect real sensors via MQTT or serial port
- Deploy to a Raspberry Pi for on-site monitoring
- Add email/SMS alerts when efficiency drops below a threshold

---

*Built with ❤️ using Flask & scikit-learn*
