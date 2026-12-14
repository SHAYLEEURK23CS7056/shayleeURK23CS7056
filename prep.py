
# AI-assisted (ChatGPT), checked against the assessment instructions.

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Original column order
COLUMNS = [
    "customer_id", "area", "area_type", "plan",
    "monthly_fee", "tenure_months", "avg_speed_mbps",
    "outages_last_3m", "support_calls_last_3m",
    "late_payments_last_6m", "payment_mode",
    "final_bill_raised", "churned"
]


# 1. Load raw data
def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# 2. Clean customer data
def clean_customers(raw):
    df = raw.copy()

    # R1: Remove unwanted spaces
    df = df.apply(lambda col: col.str.strip())

    # R2: Convert plan and area_type to Title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly fee to number
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(df["monthly_fee"])

    # R4: Convert churned Yes/No to 1/0
    df["churned"] = df["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(
        subset="customer_id", keep="first"
    )

    # R6: Keep tenure of at least 1 month
    tenure = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df.loc[tenure >= 1].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)

    # R7: Convert average speed to numeric
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert specified columns to integers
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in int_columns:
        df[col] = pd.to_numeric(df[col]).astype(int)

    return df[COLUMNS].reset_index(drop=True)


# 3. Calculate churn rate
def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


# 4. Main function
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    # Create output folder
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)

    # Save cleaned data
    clean.to_csv(out_dir / "customers_clean.csv", index=False)

    # Create two bar charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar", ax=axes[0]
    )
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")

    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar", ax=axes[1]
    )
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls")
    axes[1].set_ylabel("Churn Rate (%)")

    plt.tight_layout()
    plt.savefig(out_dir / "eda.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7,5))
    churn_rate_by(clean, "plan").plot(kind="bar")
    plt.title("Churn Rate by Internet Plan")
    plt.xlabel("Internet Plan")
    plt.ylabel("Churn Rate (%)")
    plt.tight_layout()

    plt.savefig(out_dir / "churn_by_plan.png", dpi=150)
    plt.close()

    # Print required output
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(
        f"Missing avg_speed_mbps: "
        f"{clean['avg_speed_mbps'].isna().sum()}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
