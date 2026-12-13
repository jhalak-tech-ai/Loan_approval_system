import joblib
import pandas as pd

FEATURES = [
    "age", "annual_income", "credit_score", "employment_years",
    "existing_loans", "loan_amount", "loan_term_months", "dti_ratio"
]

def predict_one(model, sample: dict):
    df = pd.DataFrame([sample])[FEATURES]
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0][1]
    return int(pred), float(proba)

def main():
    model = joblib.load("model/loan_model.pkl")
    print("✅ Model loaded\n")

    test_cases = [
        {
            "name": "Strong Applicant",
            "data": {
                "age": 35, "annual_income": 120000, "credit_score": 780,
                "employment_years": 10, "existing_loans": 0,
                "loan_amount": 30000, "loan_term_months": 36, "dti_ratio": 0.25
            }
        },
        {
            "name": "Risky Applicant",
            "data": {
                "age": 24, "annual_income": 30000, "credit_score": 520,
                "employment_years": 1, "existing_loans": 3,
                "loan_amount": 60000, "loan_term_months": 60, "dti_ratio": 0.80
            }
        },
        {
            "name": "Medium Applicant",
            "data": {
                "age": 40, "annual_income": 70000, "credit_score": 650,
                "employment_years": 5, "existing_loans": 1,
                "loan_amount": 25000, "loan_term_months": 36, "dti_ratio": 0.45
            }
        },
    ]

    for case in test_cases:
        pred, proba = predict_one(model, case["data"])
        label = "APPROVED ✅" if pred == 1 else "REJECTED ❌"
        print(f"{case['name']:20s} → {label}  (confidence: {proba:.2%})")

if __name__ == "__main__":
    main()