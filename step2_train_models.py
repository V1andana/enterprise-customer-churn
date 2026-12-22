import os
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb

# Ensure models directory exists
os.makedirs("models", exist_ok=True)

print("⏳ Loading merged data from data/processed/customers.csv...")
df = pd.read_csv("data/processed/customers.csv")

# Numeric Telco features used by both models
num_features = [
    "contract_months",
    "tenure_months",
    "mrr",
    "total_charges",
    "has_tech_support",
    "paperless_billing",
    "weekly_usage",
    "open_tickets"
]

X_num = df[num_features]
y = df["churned"]

# --- 1. TRAIN "OLD WAY" MODEL (Numbers Only) ---
print("🧠 Training Model A: Old Way (Numbers Only)...")
model_old = lgb.LGBMClassifier(
    n_estimators=60,
    learning_rate=0.05,
    random_state=42,
    verbose=-1
)
model_old.fit(X_num, y)

# --- 2. TRAIN NLP + "AI WAY" MODEL (Numbers + Support Tickets) ---
print("🚀 Training Model B: AI Way (Numbers + NLP Ticket Signals)...")
tfidf = TfidfVectorizer(max_features=60, stop_words="english")
text_matrix = tfidf.fit_transform(df["latest_ticket"].fillna("")).toarray()
text_cols = [f"tfidf_{i}" for i in range(text_matrix.shape[1])]
df_text = pd.DataFrame(text_matrix, columns=text_cols)

X_ai = pd.concat([X_num, df_text, df[["sentiment_score"]]], axis=1)

model_ai = lgb.LGBMClassifier(
    n_estimators=90,
    learning_rate=0.05,
    random_state=42,
    verbose=-1
)
model_ai.fit(X_ai, y)

# --- 3. SCORE CUSTOMERS & SAVE ARTIFACTS ---
df["risk_old"] = np.round(model_old.predict_proba(X_num)[:, 1] * 100, 1)
df["risk_ai"] = np.round(model_ai.predict_proba(X_ai)[:, 1] * 100, 1)

df.to_csv("data/processed/customers_scored.csv", index=False)

with open("models/retention_models.pkl", "wb") as f:
    pickle.dump({
        "model_old": model_old,
        "model_ai": model_ai,
        "tfidf": tfidf,
        "num_features": num_features
    }, f)

print("✅ Step 2 Complete!")
print("   • Saved 'data/processed/customers_scored.csv'")
print("   • Saved 'models/retention_models.pkl'")
