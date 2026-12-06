# CareSense | AI Clinical Intelligence

<p align="center">
  <strong>Estimating 30-day hospital readmission risk with machine learning and retrieval-derived clinical signals.</strong>
  <br />
  A full-stack prototype built with Next.js, FastAPI, XGBoost, MiniLM and FAISS.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white" alt="Python 3.10 and 3.11" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-16-black?logo=next.js" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black" alt="React 19" />
  <img src="https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white" alt="TypeScript" />
</p>

> **Responsible use:** CareSense is an educational prototype, not a clinically validated medical device. Predictions are estimates for review, not diagnoses or treatment recommendations. Do not use this project to make real patient-care decisions or submit identifiable patient information.

---

## Project demonstration

Watch the end-to-end walkthrough of the CareSense interface, patient input flow, prediction results, and dashboard.

https://github.com/user-attachments/assets/202352be-40c1-4306-bcf5-b2035166d7a0

## At a glance

| | |
|---|---|
| **Use case** | Hospital readmission risk prediction |
| **Prediction target** | Readmission within 30 days |
| **Frontend** | Next.js, React, TypeScript |
| **Backend** | FastAPI (Python) |
| **Inference model** | Exported XGBoost model |
| **Retrieval pipeline** | MiniLM embeddings + FAISS |
| **Project format** | Group project — Group 3 |

## Contents

- [Overview](#overview)
- [Application preview](#application-preview)
- [Key capabilities](#key-capabilities)
- [System architecture](#system-architecture)
- [Retrieval pipeline](#retrieval-pipeline)
- [Technology stack](#technology-stack)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [API reference](#api-reference)
- [Notebook evaluation](#notebook-evaluation)
- [Implementation notes](#implementation-notes)
- [Limitations](#limitations)
- [Team](#team)

## Overview

CareSense is designed to estimate the likelihood that a hospital encounter will be followed by a readmission within 30 days after discharge. Users enter non-identifying demographic, admission, clinical, medical-history, and financial features through a web interface. The backend prepares the input, retrieves similar historical encounters, and returns an estimated probability with a binary classification.

The project is made up of two connected applications:

- **Frontend:** patient feature entry, clinical-note input, prediction results, prediction history, and API status.
- **Backend:** feature engineering, MiniLM-based text embedding, FAISS similarity search, preprocessing, and XGBoost inference.

## Application preview

### Overview dashboard

![CareSense overview dashboard](docs/images/overview-dashboard.webp)

### Prediction result screens

<table>
  <tr>
    <th align="center">Low risk</th>
    <th align="center">Moderate risk</th>
  </tr>
  <tr>
    <td><img src="docs/images/prediction-low-risk.webp" alt="CareSense low-risk prediction screen" /></td>
    <td><img src="docs/images/prediction-moderate-risk.webp" alt="CareSense moderate-risk prediction screen" /></td>
  </tr>
</table>

<p align="center"><strong>High-risk result</strong></p>
<p align="center">
  <img src="docs/images/prediction-high-risk.webp" alt="CareSense high-risk prediction screen" width="85%" />
</p>

*Screenshots show illustrative sample records and interface states. Displayed probabilities are examples, not model accuracy or evidence of clinical performance.*

## Key capabilities

- **Patient intake:** structured demographic, admission, clinical, history/severity, and financial fields.
- **Clinical-note assistance:** text parsing helps populate supported fields; users can complete any remaining fields manually.
- **Readmission estimate:** returns a probability for the 30-day readmission target and a binary model classification.
- **Retrieval-derived features:** uses similar historical training encounters to calculate additional signals for the classifier.
- **Prediction history:** keeps saved prediction records in the current browser's `localStorage`.
- **API status:** provides a backend connection and model readiness view.
- **Demo Mode:** offers clearly labelled synthetic sample outputs when live inference is unavailable. Demo Mode does not call the trained model.

## System architecture

```mermaid
flowchart TD
    A[Patient feature entry] --> B[Next.js frontend]
    B -->|POST /predict| C[FastAPI backend]
    C --> D[Feature engineering]
    C --> E[Generate clinical note]
    E --> F[MiniLM encoder]
    F --> G[384-dimensional embedding]
    G --> H[FAISS similarity search]
    H --> I[Up to 25 similar training encounters]
    I --> J[rag_score and rag_min_dist]
    D --> K[Saved preprocessing pipeline]
    J --> K
    K --> L[Exported XGBoost model]
    L --> M[Readmission probability + classification]
    M --> B
```

## Retrieval pipeline

CareSense implements **retrieval-based, RAG-style feature engineering**:

1. The backend generates a concise clinical note from the submitted encounter features.
2. The note is encoded into a 384-dimensional vector using `sentence-transformers/all-MiniLM-L6-v2`.
3. FAISS retrieves up to 25 similar historical training encounters.
4. Historical readmission labels are combined using distance-based weights to calculate `rag_score`. The nearest-neighbour distance is also retained as `rag_min_dist`.
5. These two retrieval-derived features are added to the structured and engineered inputs before the saved preprocessing pipeline and XGBoost model run.

**Terminology note:** this is a retrieval-based feature pipeline, not a generative LLM system. Retrieved encounters contribute numerical features to the prediction model; an LLM does not generate the prediction explanation.

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript |
| UI and visualisation | Tailwind CSS, Recharts, reusable UI components |
| API | Python, FastAPI, Pydantic, Uvicorn |
| Machine learning | XGBoost, scikit-learn, pandas, NumPy |
| Text representation | Hugging Face Transformers, MiniLM |
| Vector retrieval | FAISS |
| Model artifacts | Joblib, XGBoost JSON, NumPy |

## Repository layout

```text
CareSense/
├── backend/
│   ├── artifacts/
│   │   ├── impute_dict.joblib
│   │   ├── preprocessor.joblib
│   │   ├── rag_scaler.joblib
│   │   ├── rag_y_train.npy
│   │   ├── xgb_model.json
│   │   └── faiss_index.bin       # supplied separately; not tracked in Git
│   ├── main.py
│   ├── readmission_training.ipynb
│   ├── requirements.txt
│   └── README.md
├── frontend/
│   ├── app/
│   ├── components/
│   ├── config/
│   ├── hooks/
│   ├── lib/
│   ├── public/
│   ├── package.json
│   └── .env.example
├── docs/
│   └── images/
│       ├── overview-dashboard.webp
│       ├── prediction-low-risk.webp
│       ├── prediction-moderate-risk.webp
│       └── prediction-high-risk.webp
├── .gitignore
└── README.md
```

The original CSV datasets are intentionally excluded from this public repository. Do not commit real patient records, identifiable health data, private environment files, or access tokens.

## Getting started

### Prerequisites

- Python 3.10 or 3.11
- Node.js and npm
- Git
- Internet access for the first backend start so the MiniLM model can be downloaded from Hugging Face (unless already cached)
- All required backend artifacts, including the separately supplied FAISS index

### 1. Clone the repository

```bash
git clone https://github.com/DJDas-5/CareSense-Hospital_Readmit_Risk_prediction-.git
cd CareSense-Hospital_Readmit_Risk_prediction-
```

### 2. Add the FAISS index

The backend expects six files under `backend/artifacts/`:

- `impute_dict.joblib`
- `preprocessor.joblib`
- `rag_scaler.joblib`
- `rag_y_train.npy`
- `xgb_model.json`
- `faiss_index.bin`

The five smaller files are included in this repository. The FAISS index is approximately **147 MB** and is excluded from normal Git commits because it exceeds GitHub's 100 MB per-file limit.

Copy `faiss_index.bin` from the original project files into:

```text
backend/artifacts/faiss_index.bin
```

It can alternatively be distributed separately through Git LFS or a GitHub Release asset. The raw CSV datasets are not required to run the saved inference API.

The backend also supports the `ARTIFACT_DIR` environment variable to specify a different artifact directory.

### 3. Set up and run the backend

From the repository root, open a terminal:

**Windows PowerShell**

```powershell
cd backend
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:CORS_ORIGINS = "http://localhost:3000"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux**

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
CORS_ORIGINS=http://localhost:3000 python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The first launch may download `sentence-transformers/all-MiniLM-L6-v2`. Keep this terminal running.

| Local service | URL |
|---|---|
| API root | http://127.0.0.1:8000/ |
| Health check | http://127.0.0.1:8000/health |
| Interactive API docs | http://127.0.0.1:8000/docs |

### 4. Set up and run the frontend

Open a **second terminal** from the repository root.

**Windows PowerShell**

```powershell
cd frontend
Copy-Item .env.example .env.local
```

Set the following value in `frontend/.env.local`:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

Then install dependencies and start the app:

```powershell
npm install
npm run dev
```

**macOS / Linux**

```bash
cd frontend
cp .env.example .env.local
# Set NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 in .env.local
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Keep both frontend and backend terminals running for live predictions.

> `NEXT_PUBLIC_API_BASE_URL` is exposed to the browser. It should contain only the API base URL, without an endpoint suffix, and must not contain secrets. For a deployed frontend, configure a reachable HTTPS API URL and restrict backend CORS to the required frontend origin.

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Basic API information |
| `GET` | `/health` | Backend/model readiness and inference probe |
| `POST` | `/predict` | Estimate 30-day readmission probability |

The request body uses the following outer structure:

```json
{
  "features": {
    "age": 67,
    "gender": "Female",
    "state_patient": "Odisha",
    "admit_type": "Emergency",
    "ward_type": "General"
  }
}
```

This is an **abbreviated example**, not a complete request. Live requests must include every feature column expected by the fitted preprocessing pipeline. Do not send IDs, dates, target labels, or `clinical_note` as model feature columns. The backend calculates the engineered and retrieval-derived features.

The response includes fields such as `prediction`, `prediction_label`, `probability_readmitted_30d`, `clinical_note`, `rag_score`, `rag_min_dist`, and `model`. See [backend/README.md](backend/README.md) and the interactive API docs for details.

## Notebook evaluation

The notebook reports results for selected configurations using a stratified 80/20 split: **96,000 training records** and **24,000 test records**, with an **11.84% positive-class rate**.

| Notebook configuration | AUC-ROC | F1 score | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression + RAG | **0.7777** | 0.3620 | 0.2438 | **0.7027** |
| Random Forest + RAG | 0.7711 | 0.3647 | 0.2518 | 0.6612 |
| XGBoost + Transformer ensemble + RAG | 0.7719 | **0.3681** | **0.2564** | 0.6524 |

- Logistic Regression + RAG has the highest AUC-ROC and recall among these three configurations.
- The XGBoost + Transformer ensemble + RAG has the highest F1 score and precision among these three configurations.
- No single configuration leads on every metric.

**These are notebook experiment results, not current live API metrics or clinical validation results.**

## Implementation notes

- The notebook evaluates multiple configurations, including an XGBoost + Transformer ensemble.
- The current FastAPI inference path serves the exported **XGBoost model with FAISS-derived features**.
- The full Transformer ensemble is not integrated into the current API.
- The current binary prediction uses a 0.5 model threshold. This is not a clinically validated intervention threshold.
- Demo Mode displays synthetic outputs and does not call the trained backend model.
- Prediction history is stored in the current browser's local storage, not in a shared server-side patient record.

## Limitations and responsible use

- CareSense has not undergone clinical validation or independent external validation.
- Probability calibration and the clinical suitability of the 0.5 decision threshold have not been established.
- The notebook evaluation uses an encounter-level split. A patient-level split should also be evaluated to check for the same patient's encounters appearing in both training and test sets.
- The dataset is imbalanced, and the reported precision values indicate that further threshold analysis and model improvement are needed.
- Real-world use would require privacy and security controls, clinical governance, external validation, monitoring, and integration testing.
- Do not upload real patient records, identifiable health data, credentials, or private environment files to this repository.

## Team

**Group 3 — CareSense: AI Clinical Intelligence**

- Divya Jyoti Das
- Soumya Ranjan Pradhan
- Aman Ahemad Khan
- Chidananda Sahoo

The group project covers data preparation and feature engineering, model experimentation and evaluation, MiniLM/FAISS retrieval, FastAPI inference, and the Next.js user interface. Individual task ownership is not listed because responsibilities should be confirmed by the team before being attributed.

---

<p align="center">
  <strong>CareSense — See risk. Support better care.</strong>
  <br />
  <sub>Built as an academic group project.</sub>
</p>

