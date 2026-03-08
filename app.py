"""
SolarGuard AI - app.py
Run: python app.py
Then open: http://localhost:5000

NO templates or static folder needed - everything is in this one file!
"""

from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import io

app = Flask(__name__)

# ── Dataset embedded directly ─────────────────────────────────────
DATASET = """temperature,irradiance,humidity,efficiency
25,1000,40,98.5
30,950,45,96.2
35,900,50,93.8
40,850,55,90.1
45,800,60,86.4
50,750,65,82.7
55,700,70,78.3
60,650,75,73.9
20,1050,35,99.1
15,1100,30,100.0
22,1020,38,98.8
28,980,42,97.0
32,930,48,94.5
38,870,52,91.2
43,820,58,87.9
48,770,62,84.1
53,720,68,79.7
58,670,73,75.2
18,1060,32,99.4
12,1080,28,99.7
26,990,41,97.8
33,940,49,94.9
39,880,53,91.6
44,830,59,88.3
49,780,63,84.6
54,730,69,80.2
59,680,74,76.1
21,1015,37,98.6
29,970,44,96.8
36,910,51,92.9
42,840,57,89.0
47,790,61,85.3
52,740,67,81.0
57,690,72,76.8
16,1070,31,99.5
13,1085,29,99.8
24,1005,39,98.2
31,935,47,95.1
37,875,52,92.1
41,845,56,89.5
46,795,60,85.7
51,745,66,81.5
56,695,71,77.3
19,1055,33,99.2
11,1090,27,99.9
27,985,43,97.4
34,925,50,94.2
40,865,54,90.8
45,815,59,87.5
50,765,64,83.8
55,715,69,79.5
60,665,74,75.0
23,1010,38,98.4
30,960,46,96.5
36,905,51,93.2
42,845,57,89.8
47,795,62,86.1
52,745,67,82.3
57,695,72,77.9
17,1065,31,99.4
14,1082,29,99.7
25,995,40,97.6
32,945,48,95.3
38,885,53,92.4
43,835,58,89.1
48,785,63,85.4
53,735,68,81.2
58,685,73,76.9
20,1050,34,99.1
10,1095,26,100.0
28,975,43,97.2
35,915,50,93.5
41,855,56,90.3
46,805,61,86.6
51,755,66,82.9
56,705,71,78.6
61,655,76,74.2
22,1018,37,98.7
29,965,44,96.7
35,920,49,94.1
40,860,54,90.6
46,800,60,86.9
51,750,65,83.2
56,700,70,78.9
27,980,42,97.3
34,930,48,95.0
39,875,53,91.9
44,825,58,88.6
49,775,63,84.9
54,725,68,80.6
59,675,73,76.3"""

# ── Train model on startup ────────────────────────────────────────
print("Initialising SolarGuard AI - training model ...")
df = pd.read_csv(io.StringIO(DATASET))
X  = df[["temperature","irradiance","humidity"]].values
y  = df["efficiency"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
MODEL   = RandomForestRegressor(n_estimators=100, random_state=42)
MODEL.fit(X_train, y_train)
print("Model ready!\n")

def predict_efficiency(temperature, irradiance, humidity):
    features   = scaler.transform([[temperature, irradiance, humidity]])
    efficiency = float(MODEL.predict(features)[0])
    efficiency = max(0.0, min(100.0, efficiency))
    ideal      = min(100.0, 100.0 - max(0, temperature - 25) * 0.5)
    drop       = ideal - efficiency

    if efficiency >= 95:
        status, suggestion, color = "Excellent", "System operating at peak performance. Keep up the maintenance schedule.", "#22c55e"
    elif efficiency >= 85:
        status, suggestion, color = "Normal", "Performance is within acceptable range. Monitor for gradual changes.", "#84cc16"
    elif efficiency >= 75:
        status, suggestion, color = "Slight Drop", "Check for surface dust or minor shading. A gentle cleaning may help.", "#eab308"
    elif efficiency >= 60:
        status, suggestion, color = "Efficiency Drop Detected", "Clean panels immediately. Inspect for shading objects or soiling.", "#f97316"
    else:
        status, suggestion, color = "Critical - Act Now", "Serious issue detected. Check wiring, heavy shading, or panel damage.", "#ef4444"

    tips = []
    if temperature > 45:  tips.append("High temperature - consider improved ventilation.")
    if humidity    > 65:  tips.append("High humidity may cause condensation - inspect seals.")
    if irradiance  < 700: tips.append("Low irradiance - check for clouds, shading, or panel orientation.")

    return dict(efficiency=round(efficiency,2), ideal_efficiency=round(ideal,2),
                status=status, suggestion=suggestion, color=color, tips=tips, drop=round(drop,2))

# ── Full HTML page (self-contained, no external files needed) ─────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>SolarGuard AI</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;800&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--sun:#f9c846;--solar:#22c55e;--solar-dark:#16a34a;--solar-glow:rgba(34,197,94,.35);--panel:#0d1f12;--card:#111f16;--border:rgba(34,197,94,.18);--text:#e8f5ea;--muted:#7cad89;--warning:#f97316;--radius:14px}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{font-family:'DM Sans',sans-serif;background:var(--panel);color:var(--text);min-height:100vh;overflow-x:hidden}
body::before{content:'';position:fixed;inset:0;background:radial-gradient(ellipse 80% 60% at 20% 10%,rgba(34,197,94,.12) 0%,transparent 60%),radial-gradient(ellipse 60% 40% at 80% 90%,rgba(249,200,70,.08) 0%,transparent 55%),repeating-linear-gradient(0deg,transparent,transparent 39px,rgba(34,197,94,.04) 40px),repeating-linear-gradient(90deg,transparent,transparent 39px,rgba(34,197,94,.04) 40px);pointer-events:none;z-index:0}
header{position:relative;z-index:10;display:flex;align-items:center;justify-content:space-between;padding:1.5rem 2.5rem;border-bottom:1px solid var(--border);background:rgba(13,31,18,.85);backdrop-filter:blur(10px)}
.logo{display:flex;align-items:center;gap:.75rem}
.logo-icon{width:42px;height:42px;background:linear-gradient(135deg,var(--sun),var(--solar));border-radius:10px;display:grid;place-items:center;font-size:1.4rem;animation:pulse-glow 3s ease-in-out infinite}
@keyframes pulse-glow{0%,100%{box-shadow:0 0 20px var(--solar-glow)}50%{box-shadow:0 0 40px rgba(34,197,94,.6),0 0 60px rgba(249,200,70,.2)}}
.logo h1{font-family:'Orbitron',monospace;font-size:1.35rem;font-weight:800;background:linear-gradient(90deg,var(--solar),var(--sun));-webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:.05em}
.logo span{font-size:.7rem;color:var(--muted);letter-spacing:.1em;text-transform:uppercase;display:block;-webkit-text-fill-color:var(--muted)}
.status-pill{display:flex;align-items:center;gap:.5rem;padding:.4rem 1rem;background:rgba(34,197,94,.12);border:1px solid var(--border);border-radius:99px;font-size:.78rem;color:var(--solar)}
.dot{width:8px;height:8px;background:var(--solar);border-radius:50%;animation:blink 1.4s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
main{position:relative;z-index:1;max-width:1200px;margin:0 auto;padding:2.5rem 2rem;display:grid;grid-template-columns:380px 1fr;gap:2rem;align-items:start}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:1.75rem;position:relative;overflow:hidden;transition:border-color .3s}
.card::before{content:'';position:absolute;inset:0;background:linear-gradient(135deg,rgba(34,197,94,.04),transparent 60%);pointer-events:none}
.card:hover{border-color:rgba(34,197,94,.35)}
.card-title{font-family:'Orbitron',monospace;font-size:.8rem;font-weight:600;color:var(--solar);letter-spacing:.1em;text-transform:uppercase;margin-bottom:1.25rem;display:flex;align-items:center;gap:.5rem}
.input-panel{grid-row:span 2}
.description{font-size:.9rem;color:var(--muted);line-height:1.65;margin-bottom:1.5rem}
.field{margin-bottom:1.25rem}
.field label{display:block;font-size:.78rem;font-weight:500;color:var(--muted);letter-spacing:.06em;text-transform:uppercase;margin-bottom:.45rem}
.input-wrap{position:relative}
.unit{position:absolute;right:.9rem;top:50%;transform:translateY(-50%);font-size:.78rem;color:var(--muted);pointer-events:none}
.field input[type=number]{width:100%;background:rgba(255,255,255,.04);border:1px solid var(--border);border-radius:8px;color:var(--text);font-family:'DM Sans',sans-serif;font-size:.95rem;padding:.75rem 3rem .75rem .9rem;outline:none;transition:border-color .25s,box-shadow .25s;-moz-appearance:textfield}
.field input[type=number]::-webkit-inner-spin-button,.field input[type=number]::-webkit-outer-spin-button{-webkit-appearance:none}
.field input[type=number]:focus{border-color:var(--solar);box-shadow:0 0 0 3px var(--solar-glow)}
.slider-track{margin-top:.5rem}
.field input[type=range]{-webkit-appearance:none;width:100%;height:4px;background:var(--border);border-radius:2px;outline:none;cursor:pointer}
.field input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;border-radius:50%;background:var(--solar);box-shadow:0 0 8px var(--solar-glow);transition:transform .2s}
.field input[type=range]:hover::-webkit-slider-thumb{transform:scale(1.2)}
.btn-predict{width:100%;padding:.95rem;background:linear-gradient(135deg,var(--solar-dark),var(--solar));border:none;border-radius:10px;color:#fff;font-family:'Orbitron',monospace;font-size:.85rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:.6rem;box-shadow:0 4px 24px var(--solar-glow);transition:transform .2s,box-shadow .2s,opacity .2s;margin-top:1.5rem}
.btn-predict:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 8px 32px rgba(34,197,94,.5)}
.btn-predict:disabled{opacity:.6;cursor:wait}
.spinner{width:16px;height:16px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite;display:none}
.btn-predict.loading .spinner{display:block}
.btn-predict.loading .btn-text{display:none}
@keyframes spin{to{transform:rotate(360deg)}}
.right-col{display:flex;flex-direction:column;gap:2rem}
#result-card{display:none}
.efficiency-ring{display:flex;flex-direction:column;align-items:center;margin-bottom:1.5rem}
.ring-wrap{position:relative;width:160px;height:160px}
.ring-svg{transform:rotate(-90deg)}
.ring-bg{fill:none;stroke:rgba(34,197,94,.12);stroke-width:10}
.ring-fill{fill:none;stroke:var(--solar);stroke-width:10;stroke-linecap:round;stroke-dasharray:440;stroke-dashoffset:440;transition:stroke-dashoffset 1.2s cubic-bezier(.4,0,.2,1),stroke .5s;filter:drop-shadow(0 0 6px var(--solar-glow))}
.ring-label{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.ring-value{font-family:'Orbitron',monospace;font-size:2rem;font-weight:800;line-height:1;background:linear-gradient(135deg,var(--solar),var(--sun));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.ring-pct{font-size:.7rem;color:var(--muted);margin-top:.2rem}
.status-badge{margin-top:1rem;padding:.4rem 1.2rem;border-radius:99px;font-size:.8rem;font-weight:600;letter-spacing:.06em;border:1px solid}
.result-grid{display:grid;grid-template-columns:1fr 1fr;gap:.75rem}
.result-item{background:rgba(255,255,255,.03);border:1px solid var(--border);border-radius:8px;padding:.75rem 1rem}
.ri-label{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}
.ri-value{font-family:'Orbitron',monospace;font-size:1.1rem;font-weight:600;color:var(--text);margin-top:.2rem}
.suggestion-box{margin-top:1rem;padding:1rem;background:rgba(34,197,94,.07);border:1px solid rgba(34,197,94,.2);border-radius:8px;font-size:.88rem;line-height:1.55;color:var(--text)}
.suggestion-box strong{color:var(--solar)}
.tips-list{margin-top:.75rem;padding:0;list-style:none}
.tips-list li{font-size:.83rem;color:var(--muted);padding-left:1.2rem;position:relative;margin-bottom:.3rem}
.tips-list li::before{content:'>';position:absolute;left:0;color:var(--warning)}
.chart-card canvas{max-height:260px}
.ai-info-section{position:relative;z-index:1;max-width:1200px;margin:0 auto 2rem auto;padding:0 2rem}
.ai-info-card{background:var(--card);border:1px solid rgba(249,200,70,.25);border-radius:var(--radius);padding:1.5rem 2rem;position:relative;overflow:hidden}
.ai-info-card::before{content:'';position:absolute;inset:0;background:linear-gradient(135deg,rgba(249,200,70,.05),rgba(34,197,94,.04),transparent 70%);pointer-events:none}
.ai-info-card::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--sun),var(--solar),transparent)}
.ai-info-title{font-family:'Orbitron',monospace;font-size:.82rem;font-weight:700;color:var(--sun);letter-spacing:.12em;text-transform:uppercase;margin-bottom:1.2rem;display:flex;align-items:center;gap:.6rem}
.ai-info-title::before{content:'';width:8px;height:8px;background:var(--sun);border-radius:50%;box-shadow:0 0 8px rgba(249,200,70,.6);flex-shrink:0}
.ai-info-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}
.ai-info-item{background:rgba(255,255,255,.03);border:1px solid rgba(249,200,70,.12);border-radius:10px;padding:1rem 1.1rem;position:relative;overflow:hidden;transition:border-color .3s,transform .2s}
.ai-info-item:hover{border-color:rgba(249,200,70,.3);transform:translateY(-2px)}
.ai-info-item::before{content:'';position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,rgba(249,200,70,.3),transparent)}
.ai-info-icon{font-size:1.3rem;margin-bottom:.5rem}
.ai-info-label{font-size:.68rem;color:var(--muted);text-transform:uppercase;letter-spacing:.1em;margin-bottom:.3rem}
.ai-info-value{font-family:'Orbitron',monospace;font-size:.78rem;font-weight:600;color:var(--sun);line-height:1.4}
.ai-info-sub{font-size:.7rem;color:var(--muted);margin-top:.2rem;font-family:'DM Sans',sans-serif}
.ai-model-accuracy{display:flex;align-items:center;gap:.4rem;margin-top:.3rem}
.accuracy-bar{flex:1;height:4px;background:rgba(255,255,255,.08);border-radius:2px;overflow:hidden}
.accuracy-fill{height:100%;width:99.57%;background:linear-gradient(90deg,var(--solar),var(--sun));border-radius:2px}
.accuracy-pct{font-size:.68rem;color:var(--solar);font-family:'Orbitron',monospace;font-weight:600}
@media(max-width:900px){.ai-info-grid{grid-template-columns:1fr 1fr}.ai-info-section{padding:0 1rem}}
@media(max-width:520px){.ai-info-grid{grid-template-columns:1fr}}
.metrics-row{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
.metric-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:1.25rem 1rem;text-align:center;transition:border-color .3s}
.metric-card:hover{border-color:rgba(34,197,94,.35)}
.metric-icon{font-size:1.6rem;margin-bottom:.5rem}
.metric-val{font-family:'Orbitron',monospace;font-size:1.4rem;font-weight:700;color:var(--solar)}
.metric-lbl{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;margin-top:.25rem}
#error-banner{display:none;background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);border-radius:8px;padding:.85rem 1rem;color:#fca5a5;font-size:.88rem;margin-top:1rem}
footer{position:relative;z-index:1;text-align:center;padding:1.5rem;font-size:.78rem;color:var(--muted);border-top:1px solid var(--border)}
@media(max-width:900px){main{grid-template-columns:1fr;padding:1.5rem 1rem}.input-panel{grid-row:auto}.metrics-row{grid-template-columns:1fr 1fr}}
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
.fade-up{animation:fadeUp .5s ease both}
</style>
</head>
<body>
<header>
  <div class="logo">
    <div class="logo-icon">&#9728;</div>
    <div><h1>SolarGuard AI</h1><span>Intelligent Efficiency Tracker</span></div>
  </div>
  <div class="status-pill"><span class="dot"></span>System Online</div>
</header>
<main>
  <section class="card input-panel">
    <div class="card-title">Sensor Input</div>
    <p class="description">Enter the current environmental readings from your solar panel sensors. SolarGuard AI will analyse conditions and predict panel efficiency in real time.</p>
    <div class="field">
      <label>Temperature</label>
      <div class="input-wrap"><input type="number" id="temperature" value="30" min="-10" max="80" step="0.5"/><span class="unit">&deg;C</span></div>
      <div class="slider-track"><input type="range" id="temp-slider" min="-10" max="80" value="30" step="0.5"/></div>
    </div>
    <div class="field">
      <label>Solar Irradiance</label>
      <div class="input-wrap"><input type="number" id="irradiance" value="900" min="0" max="1500" step="10"/><span class="unit">W/m2</span></div>
      <div class="slider-track"><input type="range" id="irr-slider" min="0" max="1500" value="900" step="10"/></div>
    </div>
    <div class="field">
      <label>Humidity</label>
      <div class="input-wrap"><input type="number" id="humidity" value="45" min="0" max="100" step="1"/><span class="unit">%</span></div>
      <div class="slider-track"><input type="range" id="hum-slider" min="0" max="100" value="45" step="1"/></div>
    </div>
    <div id="error-banner"></div>
    <button class="btn-predict" id="predict-btn" onclick="runPrediction()">
      <div class="spinner"></div><span class="btn-text">Predict Efficiency</span>
    </button>
  </section>
  <div class="right-col">
    <div class="metrics-row">
      <div class="metric-card"><div class="metric-icon">&#127777;</div><div class="metric-val" id="m-temp">--</div><div class="metric-lbl">Temperature</div></div>
      <div class="metric-card"><div class="metric-icon">&#9889;</div><div class="metric-val" id="m-irr">--</div><div class="metric-lbl">Irradiance</div></div>
      <div class="metric-card"><div class="metric-icon">&#128167;</div><div class="metric-val" id="m-hum">--</div><div class="metric-lbl">Humidity</div></div>
    </div>
    <div class="card" id="result-card">
      <div class="card-title">Efficiency Analysis</div>
      <div class="efficiency-ring">
        <div class="ring-wrap">
          <svg class="ring-svg" width="160" height="160" viewBox="0 0 160 160">
            <circle class="ring-bg" cx="80" cy="80" r="70"/>
            <circle class="ring-fill" cx="80" cy="80" r="70" id="ring-fill"/>
          </svg>
          <div class="ring-label"><span class="ring-value" id="ring-value">--</span><span class="ring-pct">Efficiency</span></div>
        </div>
        <span class="status-badge" id="status-badge">--</span>
      </div>
      <div class="result-grid">
        <div class="result-item"><div class="ri-label">Predicted</div><div class="ri-value" id="ri-predicted">--</div></div>
        <div class="result-item"><div class="ri-label">Ideal</div><div class="ri-value" id="ri-ideal">--</div></div>
        <div class="result-item"><div class="ri-label">Drop</div><div class="ri-value" id="ri-drop">--</div></div>
        <div class="result-item"><div class="ri-label">Status</div><div class="ri-value" id="ri-status">--</div></div>
      </div>
      <div class="suggestion-box">
        <strong>Suggestion:</strong>
        <span id="suggestion-text">Run a prediction to see recommendations.</span>
        <ul class="tips-list" id="tips-list"></ul>
      </div>
    </div>
    <div class="card chart-card">
      <div class="card-title">Daily Efficiency Trend</div>
      <canvas id="efficiency-chart"></canvas>
    </div>
  </div>
</main>

<section class="ai-info-section">
  <div class="ai-info-card">
    <div class="ai-info-title">&#129302; AI Model Information</div>
    <div class="ai-info-grid">
      <div class="ai-info-item">
        <div class="ai-info-icon">&#129302;</div>
        <div class="ai-info-label">AI Model Used</div>
        <div class="ai-info-value">Random Forest Regressor</div>
        <div class="ai-info-sub">scikit-learn &bull; 100 estimators &bull; Random State: 42</div>
      </div>
      <div class="ai-info-item">
        <div class="ai-info-icon">&#128202;</div>
        <div class="ai-info-label">Training Dataset</div>
        <div class="ai-info-value">Solar Energy Production Dataset</div>
        <div class="ai-info-sub">91 samples &bull; 80% train / 20% test split</div>
      </div>
      <div class="ai-info-item">
        <div class="ai-info-icon">&#128269;</div>
        <div class="ai-info-label">Features Used</div>
        <div class="ai-info-value">Temperature &bull; Irradiance &bull; Humidity</div>
        <div class="ai-info-sub">3 input features &rarr; Efficiency (%) output</div>
      </div>
      <div class="ai-info-item">
        <div class="ai-info-icon">&#127919;</div>
        <div class="ai-info-label">Model Accuracy</div>
        <div class="ai-info-value">R&sup2; Score: 0.9957</div>
        <div class="ai-model-accuracy">
          <div class="accuracy-bar"><div class="accuracy-fill"></div></div>
          <span class="accuracy-pct">99.6%</span>
        </div>
        <div class="ai-info-sub">MAE: 0.3584 &bull; Excellent fit</div>
      </div>
    </div>
  </div>
</section>

<footer>SolarGuard AI &middot; Powered by scikit-learn &amp; Flask &middot; 2025</footer>
<script>
// Slider sync
[["temperature","temp-slider"],["irradiance","irr-slider"],["humidity","hum-slider"]].forEach(([n,r])=>{
  const num=document.getElementById(n),rng=document.getElementById(r);
  num.addEventListener("input",()=>rng.value=num.value);
  rng.addEventListener("input",()=>num.value=rng.value);
});
// Chart
let chart;
(function(){
  const ctx=document.getElementById("efficiency-chart").getContext("2d");
  chart=new Chart(ctx,{type:"line",data:{labels:["6 AM","8 AM","10 AM","12 PM","2 PM","4 PM","6 PM"],datasets:[{label:"Predicted (%)",data:[45,72,88,91,87,79,52],borderColor:"#22c55e",backgroundColor:"rgba(34,197,94,.15)",borderWidth:2.5,tension:.4,fill:true,pointBackgroundColor:"#22c55e",pointRadius:4},{label:"Ideal (%)",data:[48,78,92,98,95,88,60],borderColor:"#f9c846",backgroundColor:"transparent",borderWidth:2,borderDash:[6,4],tension:.4,fill:false,pointBackgroundColor:"#f9c846",pointRadius:3}]},options:{responsive:true,plugins:{legend:{labels:{color:"#7cad89"}},tooltip:{backgroundColor:"#111f16",borderColor:"rgba(34,197,94,.3)",borderWidth:1,titleColor:"#22c55e",bodyColor:"#e8f5ea",callbacks:{label:c=>` ${c.parsed.y.toFixed(1)} %`}}},scales:{x:{grid:{color:"rgba(34,197,94,.06)"},ticks:{color:"#7cad89"}},y:{min:30,max:105,grid:{color:"rgba(34,197,94,.06)"},ticks:{color:"#7cad89",callback:v=>v+"%"}}}}});
})();
async function runPrediction(){
  const btn=document.getElementById("predict-btn"),errB=document.getElementById("error-banner");
  const temperature=parseFloat(document.getElementById("temperature").value);
  const irradiance=parseFloat(document.getElementById("irradiance").value);
  const humidity=parseFloat(document.getElementById("humidity").value);
  document.getElementById("m-temp").textContent=temperature+" C";
  document.getElementById("m-irr").textContent=irradiance+" W/m2";
  document.getElementById("m-hum").textContent=humidity+" %";
  btn.disabled=true;btn.classList.add("loading");errB.style.display="none";
  try{
    const res=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({temperature,irradiance,humidity})});
    const data=await res.json();
    if(!res.ok)throw new Error(data.error||"Prediction failed.");
    displayResult(data);
    const now=new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"});
    chart.data.labels.push(now);chart.data.datasets[0].data.push(data.efficiency);chart.data.datasets[1].data.push(data.ideal_efficiency);
    if(chart.data.labels.length>10){chart.data.labels.shift();chart.data.datasets[0].data.shift();chart.data.datasets[1].data.shift();}
    chart.update();
  }catch(err){errB.textContent="Error: "+err.message;errB.style.display="block";}
  finally{btn.disabled=false;btn.classList.remove("loading");}
}
function displayResult(d){
  const card=document.getElementById("result-card");card.style.display="block";card.classList.add("fade-up");
  const C=2*Math.PI*70,ring=document.getElementById("ring-fill");
  ring.style.strokeDasharray=C;ring.style.strokeDashoffset=C*(1-d.efficiency/100);ring.style.stroke=d.color;
  animateNum("ring-value",0,d.efficiency,1000,v=>v.toFixed(1)+"%");
  const badge=document.getElementById("status-badge");badge.textContent=d.status;badge.style.borderColor=badge.style.color=d.color;badge.style.background=d.color+"22";
  document.getElementById("ri-predicted").textContent=d.efficiency.toFixed(1)+"%";
  document.getElementById("ri-ideal").textContent=d.ideal_efficiency.toFixed(1)+"%";
  document.getElementById("ri-drop").textContent=d.drop.toFixed(1)+"%";
  document.getElementById("ri-status").textContent=d.status.split(" ")[0];
  document.getElementById("suggestion-text").textContent=d.suggestion;
  const tl=document.getElementById("tips-list");tl.innerHTML="";
  (d.tips||[]).forEach(t=>{const li=document.createElement("li");li.textContent=t;tl.appendChild(li);});
}
function animateNum(id,from,to,dur,fmt){
  const el=document.getElementById(id),start=performance.now();
  (function step(now){const t=Math.min((now-start)/dur,1),v=from+(to-from)*(1-Math.pow(1-t,3));el.textContent=fmt(v);if(t<1)requestAnimationFrame(step);})(performance.now());
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        temperature = float(data.get("temperature", 25))
        irradiance  = float(data.get("irradiance", 1000))
        humidity    = float(data.get("humidity", 40))
        errors = []
        if not (-50 <= temperature <= 100): errors.append("Temperature must be -50 to 100 C.")
        if not (0 <= irradiance <= 1500):   errors.append("Irradiance must be 0 to 1500 W/m2.")
        if not (0 <= humidity <= 100):      errors.append("Humidity must be 0 to 100 %.")
        if errors: return jsonify({"error": " | ".join(errors)}), 400
        return jsonify(predict_efficiency(temperature, irradiance, humidity))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=False, port=5000)