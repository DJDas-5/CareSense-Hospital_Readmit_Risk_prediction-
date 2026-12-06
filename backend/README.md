# CareSense FastAPI backend

The backend provides inference only; it does not train models. It loads saved preprocessing objects, the XGBoost model, a FAISS index, historical training labels, and the MiniLM encoder.

## Expected files

Place the following files in `backend/artifacts/`:

- `impute_dict.joblib`
- `preprocessor.joblib`
- `rag_scaler.joblib`
- `xgb_model.json`
- `faiss_index.bin`
- `rag_y_train.npy`

Five smaller files are committed. `faiss_index.bin` is approximately 147 MB and is excluded from normal Git commits because it exceeds GitHub's 100 MB per-file limit. Copy it from the original project package into `artifacts/` or distribute it separately through Git LFS / a GitHub Release asset.

Set `ARTIFACT_DIR` to override the default `backend/artifacts` path.

## Install and run

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The first launch may download `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face.

Open `http://127.0.0.1:8000/docs` for Swagger UI.

## Endpoints

- `GET /` — API information
- `GET /health` — model readiness and inference probe
- `POST /predict` — returns prediction, probability, clinical note, and retrieval features

The request format is `{"features": {...}}`. Supply every feature column expected by the fitted preprocessor, excluding IDs, dates, labels, and `clinical_note`. The backend calculates the engineered features and RAG features. Refer to the training notebook for the exact training schema.

## Model serving note

The notebook evaluates an XGBoost + Transformer ensemble, but the Transformer ensemble weights export is not enabled. The current API loads the exported XGBoost model and retrieval-derived features. Do not describe the API as serving the full ensemble.
