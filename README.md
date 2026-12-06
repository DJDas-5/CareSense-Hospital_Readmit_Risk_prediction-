# CareSense — AI Clinical Intelligence

> **Predict 30-day hospital readmission risk with structured clinical features and retrieval-augmented signals.**

CareSense is a group-built prototype that combines a Next.js web application with a FastAPI inference service. The current API uses an exported XGBoost model and retrieval-derived features from MiniLM embeddings and a FAISS index of historical training encounters.

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Frontend-Next.js%2016-black?logo=next.js)
![TypeScript](https://img.shields.io/badge/Language-TypeScript-3178C6?logo=typescript&logoColor=white)
![License](https://img.shields.io/badge/License-Not%20specified-lightgrey)

> [!IMPORTANT]
> **Research / educational prototype only.** CareSense has not been clinically validated and is not a medical device. Its output is an estimate for review, not a diagnosis or a treatment recommendation. Do not use it to make real patient-care decisions. Do not submit real or identifiable patient information to this demo.

## Contents

- [Application preview](#application-preview)
- [Project overview](#project-overview)
- [Features](#features)
- [System architecture](#system-architecture)
- [How retrieval is used](#how-retrieval-is-used)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Run locally](#run-locally)
- [API overview](#api-overview)
- [Notebook evaluation results](#notebook-evaluation-results)
- [Current implementation notes](#current-implementation-notes)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Team and project work](#team-and-project-work)

## Application preview 

### Full Project Demonstration


https://github.com/user-attachments/assets/202352be-40c1-4306-bcf5-b2035166d7a0


### Overview dashboard

![CareSense overview dashboard](docs/images/overview-dashboard.webp)

### Prediction result examples

<table>
  <tr>
    <td align="center"><strong>Low-risk example</strong></td>
    <td align="center"><strong>Moderate-risk example</strong></td>
  </tr>
  <tr>
    <td><img src="docs/images/prediction-low-risk.webp" alt="CareSense low-risk prediction result" width="100%"></td>
    <td><img src="docs/images/prediction-moderate-risk.webp" alt="CareSense moderate-risk prediction result" width="100%"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><strong>High-risk example</strong></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/images/prediction-high-risk.webp" alt="CareSense high-risk prediction result" width="85%"></td>
  </tr>
</table>

*Screenshots show illustrative sample records and interface states. The displayed probabilities are examples, not model accuracy or clinical evidence.*

## Project overview

CareSense addresses the problem of identifying hospital encounters that may be followed by a readmission within 30 days after discharge. The application accepts non-identifying patient and admission features, estimates a readmission probability, and presents the result for further review.

The project has two main parts:

1. **Frontend:** a web interface for entering information, reviewing prediction output, viewing previous results, and checking API status.
2. **Backend:** a FastAPI service that prepares features, retrieves similar historical encounters, and runs the saved XGBoost model.

## Features

- Patient intake for demographic, admission, clinical, medical-history/severity, and financial features.
- Clinical-note text parsing in the frontend to help populate supported form fields; fields not found in the note can be completed manually.
- FastAPI `POST /predict` endpoint for live inference.
- Backend-generated concise clinical note for each submitted encounter.
- MiniLM text embeddings and FAISS retrieval of up to 25 similar training encounters.
- Retrieval-derived features: `rag_score` and `rag_min_dist`.
- Estimated 30-day readmission probability and a binary prediction using the current 0.5 model threshold.
- Prediction history saved in the current browser's `localStorage`.
- Explicitly labelled Demo Mode with synthetic sample outputs when live inference is unavailable. Demo Mode does **not** call the trained model.

## System architecture

```mermaid
flowchart TD
    A[User enters patient features] --> B[Next.js frontend]
    B -->|POST /predict| C[FastAPI backend]
    C --> D[Feature engineering]
    C --> E[Generate concise clinical note]
    E --> F[MiniLM encoder]
    F --> G[384-dimensional embedding]
    G --> H[FAISS: retrieve up to 25 neighbours]
    H --> I[Historical neighbour labels]
    I --> J[rag_score and rag_min_dist]
    D --> K[Imputation and saved preprocessing]
    J --> K
    K --> L[Exported XGBoost model]
    L --> M[Probability and binary prediction]
    M --> B
```

## How retrieval is used

CareSense uses a **retrieval-based, RAG-style feature-engineering pipeline**:

1. The backend creates a concise clinical note from the submitted structured encounter features.
2. `sentence-transformers/all-MiniLM-L6-v2` encodes the note into a 384-dimensional vector.
3. FAISS searches the stored training-encounter vectors and returns up to 25 nearest neighbours.
4. The backend uses the neighbours' historical readmission labels and distance-based weights to calculate `rag_score`. It also records the nearest-neighbour distance as `rag_min_dist`.
5. These retrieval-derived values are added to the structured and engineered features before the saved preprocessing pipeline and XGBoost model run.

This is **not a generative LLM answer system**: the retrieved encounters provide numerical signals to the classifier; an LLM is not used to write a generated response.

## Technology stack

| Area | Tools |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript |
| UI and charts | Tailwind CSS, component-based UI, Recharts |
| Backend API | Python, FastAPI, Pydantic, Uvicorn |
| Machine learning | XGBoost, scikit-learn, pandas, NumPy |
| Text embeddings | Hugging Face Transformers, MiniLM |
| Similarity search | FAISS |
| Saved artifacts | Joblib, XGBoost JSON, NumPy |

## Repository structure

```text
CareSense/
├── backend/
│   ├── artifacts/
│   │   ├── impute_dict.joblib
│   │   ├── preprocessor.joblib
│   │   ├── rag_scaler.joblib
│   │   ├── rag_y_train.npy
│   │   ├── xgb_model.json
│   │   └── faiss_index.bin          # supplied separately; not in Git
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

The original CSV datasets are intentionally not included in this public repository. Keep patient-level or otherwise sensitive data out of public commits.

## Run locally

### Prerequisites

- Python 3.10 or 3.11 (the backend requirements file identifies these as the recommended project runtime)
- Node.js and npm
- Git
- Internet access on the backend's first start so Hugging Face can download the MiniLM model, unless it is already cached
- All six backend artifacts, including the separately supplied FAISS index

### 1. Get the repository

```bash
git clone https://github.com/DJDas-5/CareSense-Hospital_Readmit_Risk_prediction-.git
cd CareSense-Hospital_Readmit_Risk_prediction-
```

### 2. Add the FAISS index

The backend requires these files inside `backend/artifacts/`:

- `impute_dict.joblib`
- `preprocessor.joblib`
- `rag_scaler.joblib`
- `xgb_model.json`
- `rag_y_train.npy`
- `faiss_index.bin`

The five smaller artifacts are tracked in this repository. The FAISS index is approximately **147 MB**, exceeding GitHub's ordinary 100 MB per-file limit, so it is intentionally excluded from normal Git commits.

Obtain `faiss_index.bin` from the original project files and copy it to:

```text
backend/artifacts/faiss_index.bin
```

Alternatively, distribute it separately using Git LFS or a GitHub Release asset. The raw CSV datasets are not required to run the saved inference API.

The backend supports an optional `ARTIFACT_DIR` environment variable if you keep the artifacts in a different directory.

### 3. Start the backend

From the repository root:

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

The first backend launch may download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. Keep the backend terminal running.

- API root: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 4. Start the frontend

Open a **second terminal** from the repository root:

**Windows PowerShell**
```powershell
cd frontend
Copy-Item .env.example .env.local
```

Open `frontend/.env.local` and set:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

Then install and start:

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

Open [http://localhost:3000](http://localhost:3000). Keep both the backend and frontend running to use live predictions.

> `NEXT_PUBLIC_API_BASE_URL` is exposed to the browser. It should contain only the API base URL (no `/predict` or `/health` suffix) and must never contain secrets. For a deployed frontend, use a publicly reachable HTTPS API URL and configure backend CORS to allow only the required frontend origins.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Basic API information |
| `GET` | `/health` | Backend/model readiness and inference probe |
| `POST` | `/predict` | Estimate 30-day readmission probability |

The prediction request has this outer structure:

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

This is an **abbreviated illustration**, not a complete request body. Live requests must include all feature columns expected by the fitted preprocessing artifact. The backend calculates engineered and retrieval-based features itself. Use the interactive `/docs` page and the training notebook to inspect the complete schema.

The response includes fields such as `prediction`, `prediction_label`, `probability_readmitted_30d`, `clinical_note`, `rag_score`, `rag_min_dist`, and `model`.

## Notebook evaluation results

The training notebook reports the following selected configurations on a stratified 80/20 split: **96,000 training records** and **24,000 test records**, with an **11.84% positive-class rate**.

| Notebook configuration | AUC-ROC | F1 score | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression + RAG | **0.7777** | 0.3620 | 0.2438 | **0.7027** |
| Random Forest + RAG | 0.7711 | 0.3647 | 0.2518 | 0.6612 |
| XGBoost + Transformer ensemble + RAG | 0.7719 | **0.3681** | **0.2564** | 0.6524 |

- Logistic Regression + RAG has the highest AUC-ROC and recall among these three selected rows.
- The XGBoost + Transformer ensemble + RAG has the highest F1 score and precision among these three selected rows.
- Precision and recall reflect a trade-off; there is no single configuration that leads on every metric.

**Interpretation note:** These are results from notebook experiments. They are not measurements of current live API performance and do not establish clinical readiness.

## Current implementation notes

- The notebook evaluates multiple model configurations, including an XGBoost + Transformer ensemble.
- The current FastAPI inference path loads and serves the exported **XGBoost model with FAISS-derived features**.
- The complete Transformer ensemble is **not integrated into the current API**. Do not describe the live API as serving that ensemble.
- The API's current binary decision uses a 0.5 probability threshold. This is a model threshold, not a clinically validated intervention threshold.
- Demo Mode produces synthetic outputs in the browser and does not call the trained backend model.
- Prediction history is stored in the current browser's local storage; it is not a shared server-side patient record.

## Limitations and responsible use

- This prototype has not undergone clinical validation or independent external validation.
- Probability calibration and the suitability of the 0.5 decision threshold have not been established for clinical use.
- The evaluation uses a stratified encounter-level split. Patient-level separation should also be evaluated to check whether multiple encounters from the same patient appear across train and test sets.
- Results may be affected by class imbalance and the relatively low precision in the reported notebook configurations.
- A production system would require privacy and security controls, clinical governance, external validation, monitoring, and integration testing.
- Do not upload real patient records, identifiable health information, API credentials, or private environment files to this repository.

## Team and project work

**Group 3 — CareSense: AI Clinical Intelligence**

- Divya Jyoti Das
- Soumya Ranjan Pradhan
- Aman Ahemad Khan
- Chidananda Sahoo

The group project brings together data preparation and feature engineering, model experimentation and evaluation, MiniLM/FAISS retrieval, FastAPI inference, and the Next.js user interface. Individual task ownership is not assigned in this README; add member-specific responsibilities only after confirming the team's agreed contribution split.

## License

No open-source license has been selected for this repository. Until the team confirms ownership and licensing rights for the code and visual assets, all rights remain with their respective owners.
