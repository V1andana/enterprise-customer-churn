# from fastapi import FastAPI, HTTPException
# import joblib
# import numpy as np
# import pandas as pd

# app = FastAPI(title="Enterprise Customer Churn & Retention Engine")

# # Load trained model, SHAP explainer, and pre-computed features
# model = joblib.load("models/lgbm_churn_model.joblib")
# explainer = joblib.load("models/shap_explainer.joblib")
# feature_cols = joblib.load("models/feature_columns.joblib")
# df = pd.read_csv("data/processed/features_ready.csv")

# cat_cols = [
#     "gender",
#     "Partner",
#     "Dependents",
#     "Contract",
#     "PaperlessBilling",
#     "PaymentMethod",
# ]

# # Human-readable labels for SHAP reason codes
# FEATURE_LABELS = {
#     "Contract": "Month-to-Month / Short Contract",
#     "tenure": "Customer Tenure (Months)",
#     "MonthlyCharges": "High Monthly Billing ($)",
#     "TotalCharges": "Lifetime Spend ($)",
#     "failed_payments": "Recent Failed Payments",
#     "sentiment_t3": "Latest Support Ticket Frustration",
#     "sentiment_mean": "Overall Ticket Sentiment",
#     "sentiment_decay": "Escalating Frustration Over Time",
#     "recent_spike": "Sudden Sentiment Drop (T-2 to T-1)",
#     "PaymentMethod": "Payment Method Friction",
#     "PaperlessBilling": "Paperless Billing Flag",
# }


# def generate_retention_action(top_reasons: list[str], risk_score: float) -> str:
#   if risk_score < 0.35:
#     return "Low Risk: Maintain standard engagement & quarterly check-ins."

#   reasons_str = " ".join(top_reasons).lower()
#   if "failed payments" in reasons_str:
#     return "Billing Action: Trigger automated payment retry + offer 7-day grace period."
#   if "frustration" in reasons_str or "sentiment" in reasons_str:
#     return "Support Action: Escalate immediately to Tier-2 Senior Retention Specialist."
#   if "contract" in reasons_str:
#     return "Commercial Action: Offer 15% loyalty discount to lock in an Annual Contract."
#   if "billing" in reasons_str or "charges" in reasons_str:
#     return "Pricing Action: Propose right-sized plan bundle to lower monthly spend."
#   return "Proactive Outreach: Schedule Account Manager retention call within 24 hours."


# @app.get("/customers")
# def list_customers(limit: int = 100):
#   return df[["customerID", "Contract", "tenure", "MonthlyCharges", "Churn"]].head(
#       limit
#   ).to_dict(orient="records")


# @app.get("/predict/{customer_id}")
# def predict_churn(customer_id: str):
#   row_df = df[df["customerID"] == customer_id]
#   if row_df.empty:
#     raise HTTPException(status_code=404, detail="Customer ID not found")

#   X_row = row_df[feature_cols].copy()
#   for c in cat_cols:
#     X_row[c] = X_row[c].astype("category")

#   # 1. Predict Churn Probability
#   churn_prob = float(model.predict_proba(X_row)[0][1])

#   # 2. Compute Real-Time SHAP Reason Codes
#   shap_vals = explainer.shap_values(X_row)
#   # Handle LightGBM binary SHAP output format across versions
#   if isinstance(shap_vals, list):
#     vals = shap_vals[1][0]
#   else:
#     vals = shap_vals[0]

#   impacts = []
#   for col, val in zip(feature_cols, vals):
#     label = FEATURE_LABELS.get(col, f"NLP Ticket Topic ({col})")
#     impacts.append({"feature": label, "raw_col": col, "impact": float(val)})

#   # Sort by highest positive push toward churn
#   impacts.sort(key=lambda x: x["impact"], reverse=True)
#   top_drivers = [i for i in impacts if i["impact"] > 0][:3]
#   top_reason_names = [d["feature"] for d in top_drivers]

#   action = generate_retention_action(top_reason_names, churn_prob)

#   return {
#       "customerID": customer_id,
#       "churn_probability": round(churn_prob * 100, 1),
#       "risk_tier": (
#           "HIGH RISK"
#           if churn_prob >= 0.65
#           else ("MEDIUM RISK" if churn_prob >= 0.35 else "LOW RISK")
#       ),
#       "top_drivers": top_drivers,
#       "recommended_action": action,
#       "profile": {
#           "Contract": row_df["Contract"].values[0],
#           "Tenure_Months": int(row_df["tenure"].values[0]),
#           "Monthly_Charges": float(row_df["MonthlyCharges"].values[0]),
#           "Failed_Payments": int(row_df["failed_payments"].values[0]),
#           "Sentiment_Decay": round(float(row_df["sentiment_decay"].values[0]), 3),
#       },
#       "tickets": {
#           "oldest": row_df["ticket_1_oldest"].values[0],
#           "middle": row_df["ticket_2_middle"].values[0],
#           "latest": row_df["ticket_3_latest"].values[0],
#       },
#   }



import pickle
import os
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Revenue Retention Command Centre",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI Revenue Retention Command Centre")
st.caption("Telco + Support NLP Control Room | Intelligent Churn Prediction")


# =========================================================
# 2. LOAD DATA AND TRAINED MODELS
# =========================================================

@st.cache_resource
def load_models():
    with open("models/retention_models.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_customer_data():
    customers = pd.read_csv("data/processed/customers_scored.csv")
    timelines = pd.read_csv("data/processed/timelines.csv")
    return customers, timelines


try:
    models = load_models()

    tfidf = models["tfidf"]
    model_ai = models["model_ai"]
    num_features = models["num_features"]

    if "df" not in st.session_state:
        customers, timelines_data = load_customer_data()
        st.session_state.df = customers
        st.session_state.timelines = timelines_data

    if "selected_cust" not in st.session_state:
        st.session_state.selected_cust = st.session_state.df.iloc[0]["customer_id"]

    df = st.session_state.df
    timelines = st.session_state.timelines

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.info(
        "Check that models/retention_models.pkl, "
        "data/processed/customers_scored.csv and "
        "data/processed/timelines.csv exist."
    )
    st.stop()


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

# def predict_live_risk(row_dict, ticket_text, sentiment):

#     num_df = pd.DataFrame([
#         {k: row_dict[k] for k in num_features}
#     ])

#     ticket_matrix = tfidf.transform([ticket_text]).toarray()

#     ticket_df = pd.DataFrame(
#         ticket_matrix,
#         columns=[f"tfidf_{i}" for i in range(ticket_matrix.shape[1])]
#     )

#     sentiment_df = pd.DataFrame([
#         {"sentiment_score": sentiment}
#     ])

#     X_input = pd.concat(
#         [num_df, ticket_df, sentiment_df],
#         axis=1
#     )

#     probability = model_ai.predict_proba(X_input)[0][1]

#     return round(float(probability) * 100, 1)

def predict_live_risk(row_dict, ticket_text, sentiment):

    # 1. Numeric customer features
    num_df = pd.DataFrame([
        {k: row_dict[k] for k in num_features}
    ])

    # 2. TF-IDF ticket features
    ticket_matrix = tfidf.transform([ticket_text]).toarray()

    ticket_df = pd.DataFrame(
        ticket_matrix,
        columns=[f"tfidf_{i}" for i in range(ticket_matrix.shape[1])]
    )

    # 3. Sentiment
    sentiment_df = pd.DataFrame([
        {"sentiment_score": float(sentiment)}
    ])

    # 4. Combine features
    X_input = pd.concat(
        [num_df, ticket_df, sentiment_df],
        axis=1
    )

    # 5. Match the original model training feature order
    expected_features = list(model_ai.feature_name_)

    missing_features = set(expected_features) - set(X_input.columns)

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_input = X_input.reindex(
        columns=expected_features
    )

    # 6. Predict probability
    probability = model_ai.predict_proba(X_input)[0][1]

    return round(float(probability) * 100, 1)



def customer_options(data, extra_column="service_plan"):

    return (
        data["name"].astype(str)
        + " — "
        + data[extra_column].astype(str)
        + " ("
        + data["customer_id"].astype(str)
        + ")"
    )


def extract_customer_id(selection):

    return selection.split("(")[-1].replace(")", "").strip()


# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🛡️ Retention Command")
st.sidebar.caption("Telco + Support NLP Control Room")

screen = st.sidebar.radio(
    "Select Control Screen:",
    [
        "1. 🎯 Revenue Radar",
        "2. ⚡ Live Ticket Simulator",
        "3. 🧪 'What-If' Action Lab",
        "4. 🔍 Customer 360° ",
        "5. 🤖 AI Retention Copilot",
        # "6. 💰 Budget & Strategy Planner"
    ]
)

st.sidebar.divider()

# groq_api_key = st.sidebar.text_input(
#     "Optional: Free Groq API Key (Screen 5)",
#     type="password"
    
# )

# use_ollama = st.sidebar.checkbox(
#     "Use Local Ollama (llama3)",
#     value=False
# )
groq_api_key = ""
    


use_ollama =False


st.sidebar.divider()
st.sidebar.caption("AI-powered customer retention and revenue protection.")


# =========================================================
# SCREEN 1: REVENUE RADAR
# =========================================================

if screen == "1. 🎯 Revenue Radar":

    st.title("🎯 The Revenue Radar")

    st.markdown(
        "Compare **Traditional Analytics (Numbers Only)** "
        "vs. **AI Mode (Numbers + Support Tickets)** in real time."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        ai_mode = st.toggle(
            "🧠 AI Mode (Numbers + Support Tickets)",
            value=True
        )

    with col2:
        min_mrr = st.slider(
            "Filter: Minimum Monthly Charge ($ MRR)",
            15, 120, 50, step=5
        )

    filtered = df[df["mrr"] >= min_mrr].copy()

    risk_col = "risk_ai" if ai_mode else "risk_old"

    filtered["money_at_risk"] = (
        filtered["annual_value"] *
        (filtered[risk_col] / 100.0)
    )

    if filtered.empty:
        st.warning("No customers match the selected MRR filter.")
    else:

        k1, k2, k3 = st.columns(3)

        k1.metric(
            "Active Accounts Filtered",
            len(filtered)
        )

        k2.metric(
            "High-Risk Accounts (>65%)",
            len(filtered[filtered[risk_col] > 65])
        )

        k3.metric(
            "Annual Revenue at Risk",
            f"${filtered['money_at_risk'].sum():,.0f}",
            delta=(
                "AI Early Warning Active"
                if ai_mode
                else "Blind to Angry Tickets"
            ),
            delta_color="normal" if ai_mode else "inverse"
        )

        fig = px.scatter(
            filtered,
            x=risk_col,
            y="annual_value",
            size="mrr",
            color=risk_col,
            color_continuous_scale=[
                "#2ecc71",
                "#f1c40f",
                "#e74c3c"
            ],
            hover_name="name",
            hover_data={
                "customer_id": True,
                "service_plan": True,
                "contract_type": True,
                "mrr": True,
                "latest_ticket": True,
                risk_col: True
            },
            labels={
                risk_col: "Churn Risk (%)",
                "annual_value": "Annual Contract Value ($)"
            },
            title="Revenue Radar: Top-Right = Highest Save Priority"
        )

        fig.add_vline(
            x=65,
            line_dash="dash",
            line_color="red",
            annotation_text="Danger Threshold (65%)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Quick Customer Inspector")

        options = customer_options(filtered)

        picked = st.selectbox(
            "Select a customer to inspect:",
            options
        )

        picked_id = extract_customer_id(picked)

        st.session_state.selected_cust = picked_id

        cust = df[df["customer_id"] == picked_id].iloc[0]

        st.info(
            f"**{cust['name']} ({cust['customer_id']})** | "
            f"Plan: **{cust['service_plan']}** "
            f"({cust['contract_type']}) | "
            f"MRR: **${cust['mrr']:.2f}** | "
            f"AI Risk: **{cust['risk_ai']}%** "
            f"(Old Risk: {cust['risk_old']}%)\n\n"
            f"**Latest Ticket:** *{cust['latest_ticket']}*"
        )


# =========================================================
# SCREEN 2: LIVE TICKET SIMULATOR
# =========================================================

elif screen == "2. ⚡ Live Ticket Simulator":

    st.title("⚡ Live Ticket Simulator")

    st.markdown(
        "Submit a simulated customer complaint and observe "
        "how the AI churn prediction changes."
    )

    happy_df = df[df["risk_ai"] < 40]

    if happy_df.empty:

        st.warning("No currently low-risk customers are available.")

    else:

        target_label = st.selectbox(
            "1. Pick a currently loyal customer:",
            customer_options(happy_df)
        )

        target_id = extract_customer_id(target_label)

        idx = df[df["customer_id"] == target_id].index[0]

        row = df.loc[idx]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Current AI Risk",
            f"{row['risk_ai']}%"
        )

        c2.metric(
            "Annual Value",
            f"${row['annual_value']:,.2f}"
        )

        c3.metric(
            "Current Revenue at Risk",
            f"${row['annual_value'] * (row['risk_ai'] / 100):,.2f}"
        )

        new_msg = st.text_area(
            "2. Type a live support ticket from this customer:",
            "Billing error: You overcharged my Fiber optic bill again "
            "and internet keeps disconnecting! I want to cancel."
        )

        if st.button(
            "🚀 Send Ticket to Live AI Engine",
            type="primary"
        ):

            neg_words = [
                "cancel", "refund", "angry", "broken",
                "slow", "overcharged", "double",
                "disconnecting", "terrible", "issue",
                "problem", "error", "outage",
                "bad",
                "worst",
                "hate",
                "useless",
                "frustrated",
                "poor",
                "unacceptable",
                "leave",
                "switching",
                "charged",
                "bill",
                "fail",
                "failed",
                "down",
                "bug"
            ]

            neg_hits = sum(
                1 for word in neg_words
                if word in new_msg.lower()
            )

            new_sentiment = (
                max(-0.95, -0.40 - (0.14 * neg_hits))
                if neg_hits > 0
                else 0.45
            )

            sim_dict = row.to_dict()

            sim_dict["open_tickets"] = (
                int(row["open_tickets"]) + 1
            )

            updated_risk = predict_live_risk(
                sim_dict,
                new_msg,
                new_sentiment
            )
            # st.write("### 🔬 Prediction Debugging")

            # st.write("Submitted Ticket:", new_msg)

            # st.write("Detected Negative Words:", neg_hits)

            # st.write("Calculated Sentiment:", new_sentiment)

            # st.write("Previous Risk:", old_risk if 'old_risk' in locals() else row['risk_ai'])

            # st.write("Updated Risk:", updated_risk)

            # st.write("Numeric Features:", num_features)

            # st.write("Model Feature Count:", len(model_ai.feature_name_))

            old_risk = float(row["risk_ai"])

            # Save changes in Streamlit session
            st.session_state.df.at[idx, "latest_ticket"] = new_msg
            st.session_state.df.at[idx, "sentiment_score"] = new_sentiment
            st.session_state.df.at[idx, "open_tickets"] = sim_dict["open_tickets"]
            st.session_state.df.at[idx, "risk_ai"] = updated_risk

            st.session_state.selected_cust = target_id

            st.error(
                f"🚨 LIVE CHURN ALERT TRIGGERED FOR {row['name'].upper()}!"
            )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Updated AI Churn Risk",
                f"{updated_risk}%",
                delta=f"{updated_risk - old_risk:+.1f}%",
                delta_color="inverse"
            )

            m2.metric(
                "Updated Money at Risk",
                f"${row['annual_value'] * (updated_risk / 100):,.2f}",
                delta=(
                    f"${row['annual_value'] * ((updated_risk - old_risk) / 100):+.2f}"
                ),
                delta_color="inverse"
            )

            m3.metric(
                "Top Risk Driver",
                "Ticket NLP Sentiment + Open Ticket"
            )


# =========================================================
# SCREEN 3: WHAT-IF ACTION LAB
# =========================================================

elif screen == "3. 🧪 'What-If' Action Lab":

    st.title("🧪 'What-If' Action Lab")

    st.markdown(
        "Test retention offers before spending money "
        "so you never give away profit unnecessarily."
    )

    at_risk = df.sort_values(
        by="risk_ai",
        ascending=False
    )

    sel = st.selectbox(
        "Select At-Risk Customer:",
        customer_options(at_risk, "contract_type")
    )

    cid = extract_customer_id(sel)

    row = df[df["customer_id"] == cid].iloc[0].to_dict()

    st.write(
        f"**Profile:** Plan: **{row['service_plan']}** | "
        f"Contract: **{row['contract_type']}** | "
        f"Annual Value: **${row['annual_value']:,.2f}** | "
        f"Open Tickets: **{row['open_tickets']}** | "
        f"Tech Support: **{'Yes' if row['has_tech_support'] else 'No'}**"
    )

    st.caption(
        f"Latest Ticket: {row['latest_ticket']}"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Toggle Retention Interventions")

        resolve_tickets = st.toggle(
            "🛠️ Resolve Open Support Tickets ($40 support cost)",
            value=False
        )

        add_tech_support = st.toggle(
            "🎧 Grant Free Tech Support Add-on ($60/yr cost)",
            value=False
        )

        upgrade_contract = st.toggle(
            "📝 Lock into 1-Year Contract ($50 loyalty bonus)",
            value=False
        )

        discount_pct = st.slider(
            "🏷️ Offer Annual Renewal Discount (%)",
            0, 40, 0, step=5
        )

    sim_row = row.copy()

    sim_sent = float(row["sentiment_score"])

    action_cost = 0.0

    if resolve_tickets:

        sim_row["open_tickets"] = 0

        sim_sent += 0.35

        action_cost += 40.0

    if add_tech_support:

        sim_row["has_tech_support"] = 1

        sim_sent += 0.15

        action_cost += 60.0

    if upgrade_contract:

        sim_row["contract_months"] = max(
            12,
            sim_row["contract_months"]
        )

        sim_sent += 0.20

        action_cost += 50.0

    if discount_pct > 0:

        sim_sent += (discount_pct / 100.0) * 0.75

        action_cost += (
            row["annual_value"] *
            (discount_pct / 100.0)
        )

    new_risk = predict_live_risk(
        sim_row,
        row["latest_ticket"],
        min(0.85, sim_sent)
    )

    saved_rev = (
        row["annual_value"] *
        ((row["risk_ai"] - new_risk) / 100.0)
    )

    net_roi = saved_rev - action_cost

    with col2:

        st.subheader("Simulated Financial Outcome")

        st.metric(
            "Predicted Churn Risk",
            f"{new_risk}%",
            delta=f"{new_risk - row['risk_ai']:+.1f}%",
            delta_color="inverse"
        )

        st.metric(
            "Expected Revenue Saved",
            f"${saved_rev:,.2f}"
        )

        st.metric(
            "Total Intervention Cost",
            f"${action_cost:,.2f}"
        )

        st.metric(
            "Net Estimated ROI",
            f"${net_roi:,.2f}"
        )

        if net_roi < 0 and action_cost > 0:

            st.warning(
                f"⚠️ Unprofitable Save! This package costs "
                f"${abs(net_roi):,.2f} more than the estimated revenue saved."
            )

        elif net_roi > 0:

            st.success(
                f"✅ Profitable Save! Net positive ROI of +${net_roi:,.2f}."
            )

        else:

            st.info(
                "No additional retention intervention cost selected."
            )

    st.caption(
        "Note: Revenue saved and ROI are model-based estimates, "
        "not guaranteed financial outcomes."
    )


# =========================================================
# SCREEN 4: CUSTOMER 360° & SMART SEARCH
# =========================================================

# elif screen == "4. 🔍 Customer 360° ":

#     st.title("🔍 Customer 360° ")

#     tab1, tab2 = st.tabs([
#         "📈 Customer 360° Timeline",
#         "🔎 Semantic Ticket Search"
#     ])

#     # -------------------------
#     # TAB 1: CUSTOMER TIMELINE
#     # -------------------------

#     with tab1:

#         sel = st.selectbox(
#             "Inspect Customer History:",
#             customer_options(df)
#         )

#         cid = extract_customer_id(sel)

#         t_df = timelines[
#             timelines["customer_id"] == cid
#         ]

#         if t_df.empty:

#             st.warning("No timeline data available for this customer.")

#         else:

#             fig = go.Figure()

#             fig.add_trace(
#                 go.Scatter(
#                     x=t_df["week"],
#                     y=t_df["usage_sessions"],
#                     name="Weekly Usage Sessions",
#                     mode="lines+markers",
#                     line=dict(color="#3498db", width=3)
#                 )
#             )

#             fig.add_trace(
#                 go.Scatter(
#                     x=t_df["week"],
#                     y=t_df["sentiment"],
#                     name="Ticket Sentiment (-1 to +1)",
#                     yaxis="y2",
#                     mode="lines+markers",
#                     line=dict(
#                         color="#e74c3c",
#                         width=3,
#                         dash="dot"
#                     )
#                 )
#             )

#             fig.update_layout(
#                 title=(
#                     "Early Warning Signal: Ticket Sentiment "
#                     "Drops Before Usage Declines"
#                 ),
#                 yaxis=dict(
#                     title="Weekly Usage Sessions"
#                 ),
#                 yaxis2=dict(
#                     title="Ticket Mood (-1 to +1)",
#                     overlaying="y",
#                     side="right",
#                     range=[-1.1, 1.1]
#                 ),
#                 legend=dict(
#                     x=0.01,
#                     y=0.99
#                 )
#             )

#             st.plotly_chart(
#                 fig,
#                 use_container_width=True
#             )

#     # -------------------------
#     # TAB 2: SEMANTIC SEARCH
#     # -------------------------

#     with tab2:

#         st.markdown(
#             "Find customer complaints by meaning "
#             "across your support ticket dataset."
#         )

#         query = st.text_input(
#             "Search phrase:",
#             "network connection dropping or billing overcharge"
#         )

#         if query.strip():

#             q_vec = tfidf.transform([query])

#             all_vecs = tfidf.transform(
#                 df["latest_ticket"].fillna("").astype(str)
#             )

#             sims = cosine_similarity(
#                 q_vec,
#                 all_vecs
#             ).flatten()

#             res = df.copy()

#             res["match_score"] = np.round(
#                 sims * 100,
#                 1
#             )

#             matches = res[
#                 res["match_score"] > 8
#             ].sort_values(
#                 by="match_score",
#                 ascending=False
#             )

#             if matches.empty:

#                 st.info("No matching tickets found.")

#             else:

#                 st.dataframe(
#                     matches[
#                         [
#                             "match_score",
#                             "customer_id",
#                             "name",
#                             "service_plan",
#                             "mrr",
#                             "risk_ai",
#                             "latest_ticket"
#                         ]
#                     ],
#                     use_container_width=True
#                 )
elif screen == "4. 🔍 Customer 360° ":

    st.title("🔍 Customer 360° Timeline")

    sel = st.selectbox(
        "Inspect Customer History:",
        customer_options(df)
    )

    cid = extract_customer_id(sel)

    t_df = timelines[
        timelines["customer_id"] == cid
    ]

    if t_df.empty:

        st.warning("No timeline data available for this customer.")

    else:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=t_df["week"],
                y=t_df["usage_sessions"],
                name="Weekly Usage Sessions",
                mode="lines+markers",
                line=dict(color="#3498db", width=3)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t_df["week"],
                y=t_df["sentiment"],
                name="Ticket Sentiment (-1 to +1)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(
                    color="#e74c3c",
                    width=3,
                    dash="dot"
                )
            )
        )

        fig.update_layout(
            title=(
                "Early Warning Signal: Ticket Sentiment "
                "Drops Before Usage Declines"
            ),
            yaxis=dict(
                title="Weekly Usage Sessions"
            ),
            yaxis2=dict(
                title="Ticket Mood (-1 to +1)",
                overlaying="y",
                side="right",
                range=[-1.1, 1.1]
            ),
            legend=dict(
                x=0.01,
                y=0.99
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )



# =========================================================
# SCREEN 5: AI RETENTION COPILOT
# ACTION PLAN ONLY - NO EMAIL GENERATION
# =========================================================

elif screen == "5. 🤖 AI Retention Copilot":

    st.title("🤖 AI Retention Copilot")

    st.markdown(
        "Reads company policy rules and customer ticket history "
        "to recommend an appropriate retention action."
    )

    policy_rules = st.text_area(
        "📜 Company Retention Playbook (Editable):",

        "- Max discount allowed is 20% for customers paying > $75/mo, "
        "and 10% for others.\n"
        "- Full billing adjustment + $25 account credit allowed "
        "for billing/overcharge issues.\n"
        "- Free Tech Support add-on + priority technician dispatch "
        "for network/technical issues."
    )

    at_risk = df.sort_values(
        by="risk_ai",
        ascending=False
    )

    sel = st.selectbox(
        "Choose At-Risk Customer:",
        customer_options(at_risk)
    )

    cid = extract_customer_id(sel)

    row = df[df["customer_id"] == cid].iloc[0]

    if st.button(
        "✨ Generate Policy-Verified Save Plan",
        type="primary"
    ):

        prompt = (
            "You are a Telco Customer Retention Strategist. "
            "Provide ONLY a concise, bulleted Retention Action Plan. "
            "Do NOT write an email.\n\n"

            "Include:\n"
            "1. Approved Offer and Discount Limit.\n"
            "2. Technical/Billing Action.\n"
            "3. Policy Justification.\n\n"

            f"Customer: {row['name']} ({row['customer_id']}).\n"
            f"Plan: {row['service_plan']}.\n"
            f"Contract: {row['contract_type']}.\n"
            f"MRR: ${row['mrr']:.2f}.\n"
            f"Churn Risk: {row['risk_ai']}%.\n"
            f"Latest Support Ticket: {row['latest_ticket']}.\n"
            f"Open Tickets: {row['open_tickets']}.\n\n"

            "Strictly follow these company rules. "
            "Do not recommend an offer exceeding the limits. "
            "Do not invent policy permissions.\n\n"

            f"COMPANY POLICY:\n{policy_rules}"
        )

        output_text = ""

        # -------------------------
        # OPTION 1: GROQ API
        # -------------------------

        if groq_api_key.strip():

            try:

                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",

                    headers={
                        "Authorization": f"Bearer {groq_api_key}",
                        "Content-Type": "application/json"
                    },

                    json={
                        "model": "llama-3.1-8b-instant",
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a policy-compliant "
                                    "customer retention assistant."
                                )
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        "temperature": 0.2
                    },

                    timeout=30
                )

                resp.raise_for_status()

                output_text = (
                    resp.json()["choices"][0]["message"]["content"]
                )

            except Exception as e:

                st.warning(
                    f"Groq API unavailable ({e}). "
                    "Trying the built-in policy engine."
                )

        # -------------------------
        # OPTION 2: LOCAL OLLAMA
        # -------------------------

        elif use_ollama:

            try:

                resp = requests.post(
                    "http://localhost:11434/api/generate",

                    json={
                        "model": "llama3",
                        "prompt": prompt,
                        "stream": False
                    },

                    timeout=30
                )

                resp.raise_for_status()

                output_text = resp.json().get(
                    "response",
                    ""
                )

            except Exception as e:

                st.warning(
                    f"Local Ollama unavailable ({e}). "
                    "Trying the built-in policy engine."
                )

        # -------------------------
        # OPTION 3: BUILT-IN POLICY ENGINE
        # -------------------------

        if not output_text:

            max_disc = (
                "20%"
                if row["mrr"] > 75
                else "10%"
            )

            ticket = str(row["latest_ticket"]).lower()

            if "bill" in ticket or "charge" in ticket or "overcharge" in ticket:

                billing_action = (
                    "Review the billing issue, apply the full "
                    "billing adjustment if verified, and consider "
                    "the permitted $25 account credit."
                )

            else:

                billing_action = (
                    "No billing-specific adjustment identified. "
                    "Review the customer complaint before offering credit."
                )

            if any(
                word in ticket
                for word in [
                    "network",
                    "internet",
                    "disconnect",
                    "connection",
                    "technical"
                ]
            ):

                tech_action = (
                    "Free Tech Support add-on and priority "
                    "technician dispatch, as permitted by policy."
                )

            elif row["has_tech_support"] == 0:

                tech_action = (
                    "Review whether the Free Tech Support add-on "
                    "is appropriate under the company policy."
                )

            else:

                tech_action = (
                    "Escalate the existing technical complaint "
                    "for further investigation."
                )

            output_text = f"""
### 📋 Policy-Verified Save Plan

**Customer:** {row['name']} ({row['customer_id']})

**1. Approved Offer & Discount Limit**
- Maximum permitted discount: {max_disc}.
- Customer MRR: ${row['mrr']:.2f}/month.
- Any discount must remain within the stated company policy.

**2. Technical / Billing Action**
- Technical Action: {tech_action}
- Billing Action: {billing_action}

**3. Policy Justification**
- Current churn risk: {row['risk_ai']}%.
- Contract type: {row['contract_type']}.
- Open support tickets: {row['open_tickets']}.
- Customer complaint: {row['latest_ticket']}

**Recommendation:** Prioritize resolving the underlying customer complaint before applying a retention offer.
"""

        st.success("Retention action plan generated!")

        st.markdown(output_text)

        st.caption(
            "Recommendations are subject to verification "
            "against the actual company policy and customer account."
        )


# =========================================================
# SCREEN 6: BUDGET & STRATEGY PLANNER
# =========================================================

# elif screen == "6. 💰 Budget & Strategy Planner":

#     st.title("💰 Budget & Strategy Planner")

#     st.markdown(
#         "Allocate a fixed monthly retention budget across "
#         "strategic customer segments to maximize protected revenue."
#     )

#     budget = st.number_input(
#         "Enter Monthly Retention Budget ($):",
#         min_value=500,
#         max_value=100000,
#         value=5000,
#         step=500
#     )

#     # -------------------------
#     # CUSTOMER SEGMENTATION
#     # -------------------------

#     def categorize(r):

#         if r["risk_ai"] >= 88 and r["weekly_usage"] <= 4:

#             return "3. Too Late to Save"

#         elif r["risk_ai"] >= 50 and r["mrr"] >= 55:

#             return "1. Worth Saving (High ROI)"

#         elif r["risk_ai"] < 50:

#             return "2. Already Loyal (No Discount)"

#         else:

#             return "4. Leave Alone (Low Value)"

#     strat_df = df.copy()

#     strat_df["segment"] = strat_df.apply(
#         categorize,
#         axis=1
#     )

#     strat_df["est_save_cost"] = np.round(
#         strat_df["mrr"] * 0.20 + 35,
#         2
#     )

#     strat_df["expected_saved_arr"] = np.round(
#         strat_df["annual_value"] *
#         (strat_df["risk_ai"] / 100.0) *
#         0.65,
#         2
#     )

#     # -------------------------
#     # BUDGET ALLOCATION
#     # -------------------------

#     targets = strat_df[
#         strat_df["segment"] == "1. Worth Saving (High ROI)"
#     ].sort_values(
#         by="expected_saved_arr",
#         ascending=False
#     )

#     spent = 0.0

#     funded_ids = []

#     for _, r in targets.iterrows():

#         if spent + r["est_save_cost"] <= budget:

#             spent += r["est_save_cost"]

#             funded_ids.append(r["customer_id"])

#     funded_df = targets[
#         targets["customer_id"].isin(funded_ids)
#     ]

#     # -------------------------
#     # KEY METRICS
#     # -------------------------

#     c1, c2, c3 = st.columns(3)

#     c1.metric(
#         "Customers Funded",
#         f"{len(funded_df)} / {len(targets)} High-ROI"
#     )

#     c2.metric(
#         "Budget Utilized",
#         f"${spent:,.2f} / ${budget:,.2f}"
#     )

#     c3.metric(
#         "Protected Annual Revenue",
#         f"${funded_df['expected_saved_arr'].sum():,.2f}"
#     )

#     # -------------------------
#     # SEGMENT VISUALIZATION
#     # -------------------------

#     summary = strat_df.groupby(
#         "segment",
#         as_index=False
#     ).agg(
#         Customers=("customer_id", "count"),
#         Total_ARR=("annual_value", "sum")
#     )

#     fig = px.bar(
#         summary,
#         x="segment",
#         y="Total_ARR",
#         color="segment",
#         text="Customers",
#         title=(
#             "Customer Portfolio Breakdown "
#             "(Bar Labels = Customer Count)"
#         ),
#         labels={
#             "Total_ARR": "Total Annual Revenue ($)",
#             "segment": "Strategic Quadrant"
#         }
#     )

#     st.plotly_chart(
#         fig,
#         use_container_width=True
#     )

#     # -------------------------
#     # FUNDED CUSTOMERS
#     # -------------------------

#     st.subheader("✅ Top Priority Funded Customers")

#     if funded_df.empty:

#         st.info(
#             "No customers could be funded within the selected budget."
#         )

#     else:

#         st.dataframe(
#             funded_df[
#                 [
#                     "customer_id",
#                     "name",
#                     "service_plan",
#                     "mrr",
#                     "risk_ai",
#                     "est_save_cost",
#                     "expected_saved_arr",
#                     "latest_ticket"
#                 ]
#             ],
#             use_container_width=True
#         )

#     st.caption(
#         "Budget allocation uses estimated retention costs "
#         "and predicted protected revenue."
#     )


# =========================================================
# END OF APPLICATION
# =========================================================
