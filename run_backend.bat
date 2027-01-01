@echo off
REM Starts the FastAPI backend on http://localhost:8000  (API docs: http://localhost:8000/docs)
cd /d "%~dp0"

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate

echo Installing dependencies (first run can take a few minutes)...
pip install -r requirements.txt -q

if not exist backend\artifacts\mlp_model.pt (
    echo Training models - this takes under a minute...
    python -m backend.train
)
if not exist backend\artifacts\prescriptive_summary.json (
    echo Running SHAP + A* evaluation - about 2 minutes the first time...
    python -m backend.evaluate_prescriptive
)

echo.
echo Demo logins:  admin / admin123   or   advisor / advisor123
python -m uvicorn backend.api:app --host 0.0.0.0 --port 8000
pause
