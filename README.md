# CareSense — AI Clinical Intelligence

CareSense is a prototype clinical decision-support application that estimates the probability of **hospital readmission within 30 days**. It combines a Next.js frontend with a FastAPI inference backend. The backend uses an exported XGBoost model and retrieval-derived features built from MiniLM embeddings and a FAISS similarity index.

> **Important:** CareSense is an educational/prototype project, not a clinically validated medical device. Its estimates must not be used as a diagnosis or as a substitute for professional clinical judgement. The example screenshots contain illustrative sample patient records.

## Application preview

### Overview dashboard
![CareSense overview dashboard](docs/images/overview-dashboard.webp)

### Prediction results
| Low-risk example | Moderate-risk example |
|---|---|
| ![Low-risk prediction](docs/images/prediction-low-risk.webp) | ![Moderate-risk prediction](docs/images/prediction-moderate-risk.webp) |

![High-risk prediction](docs/images/prediction-high-risk.webp)

## What it does

- Accepts patient demographics, admission information, clinical measurements, medical history/severity, and financial features.
- Accepts a clinical note and can extract available information to help populate the form.
- Sends patient features from the browser to the FastAPI `/predict` endpoint.
- Generates a concise clinical note in the backend, embeds it with `sentence-transformers/all-MiniLM-L6-v2`, and retrieves up to 25 similar training encounters with FAISS.
- Calculates retrieval-derived features (`rag_score` and `rag_min_dist`) and passes them with structured features to the exported XGBoost model.
- Displays an estimated 30-day readmission probability and a binary classification.
- Stores prediction history in browser `localStorage`.
- Includes a clearly labelled Demo Mode for synthetic example results when live inference is unavailable.

## Architecture

```mermaid
flowchart LR
    A[Next.js frontend] -->|Patient features| B[FastAPI /predict]
    B --> C[Generate clinical note]
    C --> D[MiniLM encoder]
    D --> E[384-dimensional embedding]
    E --> F[FAISS top-25 retrieval]
    F --> G[rag_score + rag_min_dist]
    B --> H[Preprocessing + engineered features]
    G --> H
    H --> I[Exported XGBoost model]
    I --> J[Probability + classification]
    J --> A
```

**RAG implementation note:** This implementation uses retrieval-based feature engineering. It retrieves similar historical encounters and converts their outcomes into model features; it does not use a generative LLM to compose an answer.

## Technology stack

**Frontend**
- Next.js, React, TypeScript
- Tailwind CSS
- Recharts and component-based UI

**Backend / ML**
- Python, FastAPI, Pydantic
- XGBoost, scikit-learn, pandas, NumPy
- FAISS for vector similarity search
- Hugging Face Transformers / MiniLM for embeddings
- Joblib for saved preprocessing objects

## Repository structure

```text
CareSense/
├── backend/
│   ├── artifacts/
│   │   ├── impute_dict.joblib
│   │   ├── preprocessor.joblib
│   │   ├── rag_scaler.joblib
│   │   ├── xgb_model.json
│   │   ├── rag_y_train.npy
│   │   └── faiss_index.bin      # large file; distributed separately
│   ├── main.py
│   ├── requirements.txt
│   └── mini-lm_readmission (1).ipynb
├── frontend/
│   ├── app/
│   ├── components/
│   ├── config/
│   ├── hooks/
│   ├── lib/
│   ├── public/
│   ├── package.json
│   └── .env.example
└── docs/
    └── images/
```

The raw CSV datasets are not included in this public repository. Do not commit real patient information or identifiable health data.

## Run locally

### Requirements

- Python 3.10 or 3.11 recommended
- Node.js and npm
- Internet access on first backend start to download the MiniLM model from Hugging Face (unless it is already cached)
- The saved model artifacts listed below

### 1. Configure backend artifacts

The backend expects these files in `backend/artifacts/`:

- `impute_dict.joblib`
- `preprocessor.joblib`
- `rag_scaler.joblib`
- `xgb_model.json`
- `faiss_index.bin`
- `rag_y_train.npy`

The five smaller artifacts are tracked in this repository. `faiss_index.bin` is approximately 147 MB and is deliberately excluded from ordinary Git commits because it exceeds GitHub's 100 MB per-file limit. Copy it from the original project package into `backend/artifacts/`, or distribute it separately using Git LFS or a GitHub Release asset.

You can override the artifact directory with the `ARTIFACT_DIR` environment variable.

### 2. Start the FastAPI backend

```bash
cd backend
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages and start the API:

```bash
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Configure and start the frontend

Open a second terminal:

```bash
cd frontend
npm install
```

Copy `.env.example` to `.env.local` and set:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

Then run:

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

Keep both terminals running for live predictions. `NEXT_PUBLIC_API_BASE_URL` is a browser-visible configuration value; never put passwords, tokens, or private credentials in it.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | API information |
| `GET` | `/health` | Backend/model readiness and inference probe |
| `POST` | `/predict` | Predict 30-day readmission probability |

The `/predict` request uses this outer structure:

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

The example is abbreviated. A valid request must contain all feature columns expected by the fitted preprocessing pipeline. See `backend/README.md` and the notebook for the complete feature pipeline and input requirements.

A response includes fields such as:
- `prediction`
- `prediction_label`
- `probability_readmitted_30d`
- `clinical_note`
- `rag_score`
- `rag_min_dist`
- `model`

## Model evaluation (notebook experiments)

The notebook reports results for these selected configurations:

| Model configuration | AUC-ROC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression + RAG | 0.7777 | 0.3620 | 0.2438 | 0.7027 |
| Random Forest + RAG | 0.7711 | 0.3647 | 0.2518 | 0.6612 |
| XGBoost + Transformer ensemble + RAG | 0.7719 | 0.3681 | 0.2564 | 0.6524 |

The notebook describes a stratified 80/20 split (96,000 training records and 24,000 test records) with an 11.84% positive-class rate. These are notebook evaluation results, **not current live API performance**. The current API loads the exported XGBoost model with retrieval-derived features; the notebook's full Transformer ensemble is not integrated into the current API inference path.

## Limitations and responsible use

- This is a prototype and has not been clinically validated or externally validated.
- Output probabilities are model estimates; calibration and decision-threshold suitability have not been established.
- Dataset split design should be further checked for patient-level overlap between training and test partitions.
- The live API uses XGBoost plus retrieval-derived features, not the full notebook ensemble.
- Demo Mode uses synthetic example outputs and must not be described as live model inference.
- Production use would require privacy/security controls, clinical governance, robust external validation, monitoring, and integration testing.

## Team

Group project developed as **CareSense — AI Clinical Intelligence**.

## License

No license has been added yet. Add an appropriate license only after confirming that the team has the rights to publish all included source code and assets.
