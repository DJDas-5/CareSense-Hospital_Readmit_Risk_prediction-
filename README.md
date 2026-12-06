# CareSense — AI Clinical Intelligence

CareSense is a prototype clinical decision-support application that estimates the probability of hospital readmission within 30 days. It combines a Next.js frontend with a FastAPI inference backend using an exported XGBoost model and FAISS/MiniLM retrieval-derived features.

> **Responsible use:** This is an educational prototype, not a clinically validated medical device. Predictions are estimates for review and must not replace professional clinical judgement. Do not upload real or identifiable patient data.

## What is included
- Next.js, React and TypeScript frontend
- FastAPI backend and inference endpoint
- Training/evaluation notebook
- Exported XGBoost and preprocessing artifacts
- MiniLM embeddings + FAISS retrieval pipeline
- Demo Mode, prediction results and browser-local prediction history
- Screenshots and setup instructions in the project package

## Architecture
1. User enters patient/admission/clinical/history/financial features.
2. Frontend sends the feature payload to FastAPI `POST /predict`.
3. Backend generates a concise clinical note and encodes it with `sentence-transformers/all-MiniLM-L6-v2`.
4. FAISS retrieves up to 25 similar historical training encounters.
5. The backend derives `rag_score` and `rag_min_dist`, preprocesses the tabular features, and calls the exported XGBoost model.
6. Frontend displays estimated 30-day readmission probability and classification.

This is retrieval-based feature engineering (RAG-style), not a generative LLM response system.

## Important model-serving distinction
The notebook evaluates Logistic Regression + RAG, Random Forest + RAG, and an XGBoost + Transformer ensemble + RAG. The current FastAPI implementation serves the exported XGBoost model with retrieval-derived features; the complete Transformer ensemble is not integrated into the API.

Notebook evaluation results:
| Configuration | AUC-ROC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression + RAG | 0.7777 | 0.3620 | 0.2438 | 0.7027 |
| Random Forest + RAG | 0.7711 | 0.3647 | 0.2518 | 0.6612 |
| XGBoost + Transformer ensemble + RAG | 0.7719 | 0.3681 | 0.2564 | 0.6524 |

These are notebook results, not current live API metrics or clinical validation.

## Run locally
See the detailed `README.md` in the project package, plus:
- `backend/README.md` for API setup and model artifact requirements
- `frontend/README.md` for frontend setup
- `backend/requirements.txt` for Python dependencies

Frontend uses `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000` for local development.

### Large FAISS file
`faiss_index.bin` is approximately 147 MB, above GitHub's ordinary 100 MB per-file limit. It is excluded from normal Git commits. Obtain it from the original project archive and place it in `backend/artifacts/faiss_index.bin`, or distribute it separately via Git LFS / a GitHub Release asset. The app needs this file for live FAISS retrieval.

## License
No license has been added. Confirm team ownership and applicable dataset/code rights before choosing a license and publishing additional data.
