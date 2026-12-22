import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# Ensure processed output directory exists
os.makedirs("data/processed", exist_ok=True)

print("⏳ Loading datasets from data/raw/ folder...")
telco = pd.read_csv("data/raw/telco_churn.csv")
tickets = pd.read_csv("data/raw/customer_support_tickets.csv")

# --- 1. CLEAN TELCO CHURN DATA ---
telco["TotalCharges"] = pd.to_numeric(telco["TotalCharges"], errors="coerce")
telco["TotalCharges"] = telco["TotalCharges"].fillna(telco["MonthlyCharges"])

telco["churned"] = (telco["Churn"].str.strip() == "Yes").astype(int)

contract_map = {"Month-to-month": 0, "One year": 12, "Two year": 24}
telco["contract_months"] = telco["Contract"].map(contract_map).fillna(0).astype(int)

telco["has_tech_support"] = (telco["TechSupport"] == "Yes").astype(int)
telco["paperless_billing"] = (telco["PaperlessBilling"] == "Yes").astype(int)
telco["annual_value"] = np.round(telco["MonthlyCharges"] * 12, 2)

# Sample 1,000 customers for a snappy dashboard
telco_sample = telco.sample(n=min(1000, len(telco)), random_state=42).reset_index(drop=True)

# --- 2. CLEAN CUSTOMER SUPPORT TICKETS ---
tickets["Ticket Subject"] = tickets["Ticket Subject"].fillna("General Inquiry")
tickets["Ticket Description"] = tickets["Ticket Description"].fillna("")
tickets["raw_text"] = tickets["Ticket Subject"] + ": " + tickets["Ticket Description"]

def calc_sentiment(row):
    rating = row.get("Customer Satisfaction Rating", np.nan)
    status = str(row.get("Ticket Status", ""))
    if pd.notna(rating):
        base = (float(rating) - 3.0) * 0.45
    else:
        base = -0.55 if status in ["Open", "Pending Customer Response"] else 0.35
    return round(float(np.clip(base + np.random.uniform(-0.1, 0.1), -0.98, 0.98)), 2)

tickets["sentiment_score"] = tickets.apply(calc_sentiment, axis=1)

neg_tickets = tickets[tickets["sentiment_score"] < 0].reset_index(drop=True)
pos_tickets = tickets[tickets["sentiment_score"] >= 0].reset_index(drop=True)

if len(neg_tickets) == 0:
    neg_tickets = tickets.copy()
if len(pos_tickets) == 0:
    pos_tickets = tickets.copy()

# --- 3. SMART FUSION OF CUSTOMERS + TICKETS ---
merged_rows = []
timeline_rows = []

first_names = ["Aarav", "Priya", "Liam", "Emma", "Noah", "Olivia", "Rohan", "Ananya", "Lucas", "Mia", "Vikram", "Sophia", "Ethan", "Diya", "Mason", "Neha", "Kabir", "Elena"]
last_names = ["Sharma", "Patel", "Smith", "Johnson", "Williams", "Brown", "Verma", "Nair", "Garcia", "Miller", "Davis", "Gupta", "Wilson", "Reddy", "Taylor", "Menon"]

for idx, row in telco_sample.iterrows():
    cust_id = row["customerID"]
    display_name = f"{first_names[idx % len(first_names)]} {last_names[(idx * 3) % len(last_names)]}"
    service_name = row["InternetService"] if row["InternetService"] != "No" else "Mobile & Voice Plan"

    use_neg = (row["churned"] == 1 and np.random.rand() < 0.88) or (row["churned"] == 0 and np.random.rand() < 0.12)

    if use_neg:
        t_row = neg_tickets.iloc[idx % len(neg_tickets)]
        open_tickets = np.random.randint(1, 4)
    else:
        t_row = pos_tickets.iloc[idx % len(pos_tickets)]
        open_tickets = 0

    clean_ticket = str(t_row["raw_text"]).replace("{product_purchased}", f"{service_name} Plan")
    clean_ticket = " ".join(clean_ticket.split())[:220]

    base_usage = np.random.randint(12, 35) if row["churned"] == 0 else np.random.randint(2, 18)

    merged_rows.append({
        "customer_id": cust_id,
        "name": display_name,
        "service_plan": service_name,
        "contract_type": row["Contract"],
        "contract_months": row["contract_months"],
        "tenure_months": int(row["tenure"]),
        "mrr": float(row["MonthlyCharges"]),
        "total_charges": float(row["TotalCharges"]),
        "annual_value": float(row["annual_value"]),
        "has_tech_support": int(row["has_tech_support"]),
        "paperless_billing": int(row["paperless_billing"]),
        "weekly_usage": int(base_usage),
        "open_tickets": int(open_tickets),
        "ticket_type": str(t_row.get("Ticket Type", "Technical issue")),
        "latest_ticket": clean_ticket,
        "sentiment_score": float(t_row["sentiment_score"]),
        "churned": int(row["churned"])
    })

    for w in range(8, 0, -1):
        week_str = (datetime.now() - timedelta(weeks=w)).strftime("%Y-%m-%d")
        if row["churned"] == 1:
            w_usage = max(1, int(base_usage + (w * 1.4) + np.random.randint(-2, 2)))
            w_sent = round(max(-1.0, min(1.0, 0.45 - ((8 - w) * 0.15))), 2)
        else:
            w_usage = max(2, int(base_usage + np.random.randint(-3, 3)))
            w_sent = round(max(-1.0, min(1.0, float(t_row["sentiment_score"]) + np.random.uniform(-0.1, 0.1))), 2)

        timeline_rows.append({
            "customer_id": cust_id,
            "week": week_str,
            "usage_sessions": w_usage,
            "sentiment": w_sent
        })

df_out = pd.DataFrame(merged_rows)
df_time = pd.DataFrame(timeline_rows)

df_out.to_csv("data/processed/customers.csv", index=False)
df_time.to_csv("data/processed/timelines.csv", index=False)

print("✅ Step 1 Complete!")
print(f"   • Saved 'data/processed/customers.csv' ({len(df_out)} merged records)")
print(f"   • Saved 'data/processed/timelines.csv' ({len(df_time)} weekly history rows)")
