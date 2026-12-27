# VOLATIS / Day 45

[![Watch the demo](media/poster.jpg)](media/demo.mp4)

▶ **[Watch the demo video](media/demo.mp4)**

Synthetic financial time-series research. Exact locked palette. Windows PowerShell: cd backend; py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1; python -m pip install -r requirements.txt; python -m uvicorn main:app --port 8000. Open http://localhost:8000. Run python validate.py and python train.py from backend to reproduce checks and fixed-estimation forecasts. All 50 original deliverables are in reference/. Live rolling and EWMA plus stationary GARCH shock scenario; reference regime, range, diagnostics, portfolio schedules. Three fixed-fit Gaussian zero-mean GARCH models, with EWMA and rolling baseline, evaluated on validation and test without model selection. Initial fit uses first 20 training observations as a variance seed; evaluation is causal. No browser visual test, no EGARCH/GJR fitting, multi-horizon forecast evaluation, or full acceptance fixtures. No real investment recommendations.
