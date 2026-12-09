
import os
import numpy as np
import pandas as pd


def load_and_merge_data(
    telco_path: str = "data/raw/telco_churn.csv",
    tickets_path: str = "data/raw/customer_support_tickets.csv",
    output_path: str = "data/processed/merged_churn_tickets.csv",
) -> pd.DataFrame:
    print("Loading raw datasets...")
    telco_df = pd.read_csv(telco_path)
    tickets_df = pd.read_csv(tickets_path)

    # 1. Clean Telco Churn Data
    telco_df["TotalCharges"] = pd.to_numeric(
        telco_df["TotalCharges"], errors="coerce"
    ).fillna(0.0)
    telco_df["Churn_Flag"] = (telco_df["Churn"] == "Yes").astype(int)

    # 2. Clean Support Ticket Text
    # Combine subject and description into a single rich text field
    tickets_df["Ticket Subject"] = tickets_df["Ticket Subject"].fillna(
        "General Inquiry"
    )
    tickets_df["Ticket Description"] = tickets_df[
        "Ticket Description"
    ].fillna("")
    tickets_df["full_text"] = (
        tickets_df["Ticket Subject"] + ": " + tickets_df["Ticket Description"]
    )

    # Replace placeholder product names with realistic SaaS/Telecom context
    tickets_df["full_text"] = tickets_df["full_text"].str.replace(
        r"\{product_purchased\}", "your subscription service", regex=True
    )

    # Split tickets into negative/unresolved vs neutral/resolved pools
    negative_tickets = tickets_df[
        tickets_df["Ticket Status"].isin(["Open", "Pending Customer Response"])
    ]["full_text"].values
    neutral_tickets = tickets_df[tickets_df["Ticket Status"] == "Closed"][
        "full_text"
    ].values

    # Fallback in case column values differ slightly
    if len(negative_tickets) == 0 or len(neutral_tickets) == 0:
        midpoint = len(tickets_df) // 2
        negative_tickets = tickets_df["full_text"].iloc[:midpoint].values
        neutral_tickets = tickets_df["full_text"].iloc[midpoint:].values

    # 3. Map 3 Sequential Tickets per Customer (T-3, T-2, T-1 before snapshot)
    np.random.seed(42)
    records = []

    print(
        f"Merging {len(telco_df)} customer profiles with support ticket histories..."
    )
    for _, row in telco_df.iterrows():
        is_churn = row["Churn_Flag"] == 1

        # Churned users have a higher probability of escalating negative tickets over time
        if is_churn:
            t1 = np.random.choice(
                neutral_tickets if np.random.rand() < 0.6 else negative_tickets
            )
            t2 = np.random.choice(
                negative_tickets if np.random.rand() < 0.7 else neutral_tickets
            )
            t3 = np.random.choice(
                negative_tickets if np.random.rand() < 0.85 else neutral_tickets
            )
            failed_payments = np.random.choice([0, 1, 2, 3], p=[0.3, 0.3, 0.25, 0.15])
        else:
            t1 = np.random.choice(
                neutral_tickets if np.random.rand() < 0.8 else negative_tickets
            )
            t2 = np.random.choice(
                neutral_tickets if np.random.rand() < 0.85 else negative_tickets
            )
            t3 = np.random.choice(
                neutral_tickets if np.random.rand() < 0.9 else negative_tickets
            )
            failed_payments = np.random.choice([0, 1], p=[0.88, 0.12])

        records.append({
            "customerID": row["customerID"],
            "gender": row["gender"],
            "SeniorCitizen": row["SeniorCitizen"],
            "Partner": row["Partner"],
            "Dependents": row["Dependents"],
            "tenure": row["tenure"],
            "Contract": row["Contract"],
            "PaperlessBilling": row["PaperlessBilling"],
            "PaymentMethod": row["PaymentMethod"],
            "MonthlyCharges": row["MonthlyCharges"],
            "TotalCharges": row["TotalCharges"],
            "failed_payments": failed_payments,
            "ticket_1_oldest": t1,
            "ticket_2_middle": t2,
            "ticket_3_latest": t3,
            "Churn": row["Churn_Flag"],
        })

    merged_df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    merged_df.to_csv(output_path, index=False)
    print(f"Success! Saved merged dataset ({merged_df.shape}) to {output_path}")
    return merged_df


if __name__ == "__main__":
    load_and_merge_data()
