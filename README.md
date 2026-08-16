# VigilCore

**Early-Stage Anomaly Detection for Real-Time Predictive Maintenance of Rotating Machinery**

Team: TechTriX | CIT HackFusion 2026
Team Leader: Anitha Shree A S | Members: Roshini J, Giridharan R, Harish Kumar S

---

## Problem

Rotating machinery (motors, bearings, pumps) fails without warning. Bearing wear,
misalignment, and lubrication loss build up gradually with no obvious symptom until
failure — and fixed-threshold vibration/temperature alarms only trigger once a fault
has already grown severe. This leads to costly, unplanned downtime.

## Solution

VigilCore builds a live, per-machine baseline of "normal" operating behaviour from
sensor data (vibration, temperature, current, acoustic) and flags the **earliest**
deviation from that baseline — well before a fixed-threshold alarm would fire.

```
Sensors → Ingestion → Preprocessing → Feature Extraction → Anomaly Model → Risk Score → Alert
```

## Tech Stack

| Layer | Tools |
|---|---|
| Data & ML | Python, NumPy, Pandas, Scikit-learn (Isolation Forest) |
| Backend / API | FastAPI |
| Frontend Dashboard | HTML + Chart.js (lightweight demo version of the React dashboard) |

> **Scope note:** This repo contains a working end-to-end prototype using simulated
> sensor data. Edge deployment, deep-learning fault classification, and federated
> learning are listed as **future scope**, not claimed as built — see slide 6/8 of
> the presentation deck.

## Project Structure

```
VigilCore/
├── data-pipeline/
│   └── generate_sample_data.py   # simulates sensor data with an injected fault-drift pattern
├── model/
│   ├── train_model.py            # trains an Isolation Forest baseline model
│   ├── predict.py                # loads model, scores a live reading, gives feature attribution
│   └── vigilcore_model.pkl       # (generated after training)
├── backend/
│   └── main.py                   # FastAPI app: /api/history, /api/predict, /api/health
├── frontend/
│   └── index.html                # live dashboard (risk score chart + status cards)
├── data/                         # generated CSVs land here
├── requirements.txt
└── README.md
```

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Generate sample sensor data**
```bash
cd data-pipeline
python generate_sample_data.py
```

**3. Train the anomaly detection model**
```bash
cd ../model
python train_model.py
```

**4. Start the backend API**
```bash
cd ../backend
uvicorn main:app --reload --port 8000
```
API docs available at `http://localhost:8000/docs`

**5. Open the dashboard**
Open `frontend/index.html` directly in a browser (make sure the backend from step 4
is running, since the dashboard fetches from `http://localhost:8000`).

## What's Built vs Planned

**✓ Built / Working**
- Simulated sensor data pipeline with an injected early-fault drift pattern
- Isolation Forest anomaly-scoring model with basic feature-level explainability
- FastAPI inference endpoint (`/api/predict`, `/api/history`)
- Live dashboard showing risk score trend and machine status

**○ Planned / Future**
- Edge deployment for low-latency on-device inference
- Deep-learning fault classification (mapping anomaly → probable cause)
- Remaining Useful Life (RUL) estimation
- Integration with real plant SCADA/CMMS systems
- Federated learning across multiple sites
- Validation on a public bearing-fault dataset (e.g. NASA IMS / CWRU bearing dataset)

## Team

- Anitha Shree A S (Team Leader)
- Roshini J
- Giridharan R
- Harish Kumar S
