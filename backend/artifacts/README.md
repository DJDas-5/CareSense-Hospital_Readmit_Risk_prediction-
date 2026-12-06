# Backend artifacts

The backend expects the following saved model artifacts in this directory:

- `impute_dict.joblib`
- `preprocessor.joblib`
- `rag_scaler.joblib`
- `xgb_model.json`
- `faiss_index.bin`
- `rag_y_train.npy`

The first five smaller files (excluding the FAISS index) are tracked in the repository. The approximately 147 MB `faiss_index.bin` is intentionally ignored by Git because GitHub blocks regular Git files larger than 100 MB.

Copy `faiss_index.bin` from the original project archive into this directory before starting the live API. Alternatively, configure Git LFS and publish the index through LFS.
