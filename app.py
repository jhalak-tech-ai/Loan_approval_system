from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(title="Credit Card Loan Approval API", version="1.0")

# Static + templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model once at startup
MODEL_PATH = "model/loan_model.pkl"
model = joblib.load(MODEL_PATH)

FEATURES = [
    "age", "annual_income", "credit_score", "employment_years",
    "existing_loans", "loan_amount", "loan_term_months", "dti_ratio"
]

# ---------- Pydantic Schema ----------
class LoanApplication(BaseModel):
    age: int = Field(..., ge=18, le=100)
    annual_income: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=900)
    employment_years: int = Field(..., ge=0, le=60)
    existing_loans: int = Field(..., ge=0, le=20)
    loan_amount: float = Field(..., gt=0)
    loan_term_months: int = Field(..., gt=0)
    dti_ratio: float = Field(..., ge=0, le=1)

# ---------- Routes ----------
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/predict")
async def predict(application: LoanApplication):
    try:
        df = pd.DataFrame([application.dict()])[FEATURES]
        pred = int(model.predict(df)[0])
        proba = float(model.predict_proba(df)[0][1])

        if pred == 1:
            message = "Loan Approved ✅"
        else:
            message = "Loan Rejected ❌"

        # Risk band
        if proba >= 0.75:
            band = "Low Risk"
        elif proba >= 0.45:
            band = "Medium Risk"
        else:
            band = "High Risk"

        return {
            "approved": pred,
            "probability": round(proba, 4),
            "confidence_percent": round(proba * 100, 2),
            "message": message,
            "risk_band": band
        }
    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)