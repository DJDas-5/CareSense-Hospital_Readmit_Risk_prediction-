# CareSense frontend

Next.js / React / TypeScript web interface for CareSense.

## Requirements
- Node.js (current LTS recommended)
- npm

## Configure
Create `.env.local` next to `package.json`:

```env
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

For live inference, this must point to the reachable FastAPI backend base URL. Do not add `/predict` or `/health`. Never put secrets in `NEXT_PUBLIC_` variables.

## Run

```bash
npm install
npm run dev
```

Open http://localhost:3000. Keep the FastAPI backend running separately for live predictions.

## Demo mode
The frontend includes a labelled Demo Mode that shows synthetic examples when live inference is unavailable. Demo outputs are not produced by the trained model.

## Prediction history
History is stored in the current browser's local storage; it is not shared between devices or browsers.

See the root README for the complete project architecture, backend setup, model evaluation, and responsible-use notes.
