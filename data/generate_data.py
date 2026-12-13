import pandas as pd
import numpy as np

np.random.seed(42)
N = 2000

def generate_dataset():
    data = {
        "age": np.random.randint(21, 65, N),
        "annual_income": np.random.randint(20000, 200000, N),
        "credit_score": np.random.randint(300, 900, N),
        "employment_years": np.random.randint(0, 30, N),
        "existing_loans": np.random.randint(0, 5, N),
        "loan_amount": np.random.randint(5000, 100000, N),
        "loan_term_months": np.random.choice([12, 24, 36, 48, 60], N),
        "dti_ratio": np.round(np.random.uniform(0.1, 0.9, N), 2),  # debt-to-income
    }
    df = pd.DataFrame(data)

    # Business rule to create target label (0 = Rejected, 1 = Approved)
    score = (
        (df["credit_score"] / 900) * 0.40
        + (df["annual_income"] / 200000) * 0.20
        + (df["employment_years"] / 30) * 0.15
        + ((1 - df["dti_ratio"]) * 0.15)
        + ((1 - df["existing_loans"] / 5) * 0.10)
    )

    # Add slight noise to make it realistic
    noise = np.random.normal(0, 0.05, N)
    df["approved"] = ((score + noise) > 0.55).astype(int)

    df.to_csv("data/loan_data.csv", index=False)
    print(f"✅ Dataset generated: {df.shape}")
    print(f"Approved: {df['approved'].sum()} | Rejected: {(df['approved']==0).sum()}")
    print(df.head())

if __name__ == "__main__":
    generate_dataset()