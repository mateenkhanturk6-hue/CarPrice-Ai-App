import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

# Page Configuration
st.set_page_config(
    page_title="CarPrice AI Pro | Enterprise Automotive Suite",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise CSS
st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #334155;
        text-align: center;
        color: white;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    .price-highlight {
        font-size: 32px;
        font-weight: 800;
        color: #38bdf8;
        margin: 6px 0;
    }
    .sub-text {color: #94a3b8; font-size: 13px; letter-spacing: 0.5px;}
    .badge {
        background-color: #0284c7;
        color: white;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# Load Dataset & Auto-Train Cached Model (No large .pkl file needed!)
@st.cache_resource
def load_assets():
    df = pd.read_csv("pak_used_cars.csv")
    X = df.drop(columns=["Price_PKR"])
    y = df["Price_PKR"]
    ohe = OneHotEncoder(handle_unknown="ignore")
    column_trans = make_column_transformer(
        (ohe, ["Company", "Model", "Fuel_Type", "City"]),
        remainder="passthrough"
    )
    model = make_pipeline(column_trans, RandomForestRegressor(n_estimators=100, random_state=42))
    model.fit(X, y)
    return model, df

model, df = load_assets()

# Helper Function for Adjusted Valuation
def calculate_adjusted_price(company, car_model, year, mileage, engine, fuel, city, condition, transmission, owner):
    input_df = pd.DataFrame([[company, car_model, year, mileage, engine, fuel, city]],
                            columns=["Company", "Model", "Year", "Mileage", "Engine_CC", "Fuel_Type", "City"])
    base_pred = model.predict(input_df)[0]

    cond_map = {
        "Bumper-to-Bumper Genuine (10/10)": 1.04,
        "Minor Touchups (8.5/10)": 1.00,
        "Outer Showered (7/10)": 0.92,
        "Major Accidental / Work Required": 0.78
    }
    trans_adj = 180000 if transmission == "Automatic" else 0
    owner_map = {"1st Owner": 1.02, "2nd Owner": 1.00, "3rd+ Owner": 0.96}

    final_price = (base_pred * cond_map[condition] * owner_map[owner]) + trans_adj
    return max(650000, final_price), input_df

# Sidebar — Vehicle Configuration
st.sidebar.markdown("## 🚘 CarPrice AI <span class='badge'>PRO</span>", unsafe_allow_html=True)
st.sidebar.caption("All-in-One Vehicle Appraisal & Market Intelligence")
st.sidebar.divider()

company = st.sidebar.selectbox("Manufacturer / Make", sorted(df["Company"].unique()))
filtered_models = sorted(df[df["Company"] == company]["Model"].unique())
car_model = st.sidebar.selectbox("Vehicle Model", filtered_models)
year = st.sidebar.slider("Manufacturing Year", 2010, 2025, 2021)
mileage = st.sidebar.number_input("Odometer Reading (KM)", min_value=1000, max_value=250000, value=42000, step=1000)

col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    fuel = st.selectbox("Fuel", ["Petrol", "Hybrid"])
with col_s2:
    transmission = st.selectbox("Gearbox", ["Automatic", "Manual"])

condition = st.sidebar.selectbox("Inspection Grade", [
    "Bumper-to-Bumper Genuine (10/10)",
    "Minor Touchups (8.5/10)",
    "Outer Showered (7/10)",
    "Major Accidental / Work Required"
])
owner = st.sidebar.selectbox("Ownership History", ["1st Owner", "2nd Owner", "3rd+ Owner"])
city = st.sidebar.selectbox("Registration City", sorted(df["City"].unique()))

engine = int(df[df["Model"] == car_model]["Engine_CC"].iloc[0])
st.sidebar.info(f"**Engine:** {engine} CC | **City:** {city}")
st.sidebar.divider()
st.sidebar.caption("Developed by **Abdul Mateen** (F25BDOCS1M01216)\nDept. of Computer Science | Sec 5M")

# Main Dashboard Header
st.title("🚘 CarPrice AI Pro — Automotive Valuation & Market Intelligence Suite")
st.markdown("AI-powered market appraisal combining **Random Forest Regression** with real-world inspection & financing analytics.")
st.divider()

# Calculate Main Valuation
predicted_price, input_df = calculate_adjusted_price(
    company, car_model, year, mileage, engine, fuel, city, condition, transmission, owner
)
low_est = predicted_price * 0.96
high_est = predicted_price * 1.04

# Top 4 KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
        <div class="metric-card">
            <div class="sub-text">FAIR MARKET VALUATION</div>
            <div class="price-highlight">PKR {predicted_price:,.0f}</div>
            <div class="sub-text">AI + Inspection Adjusted</div>
        </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
        <div class="metric-card">
            <div class="sub-text">INSTANT DEALER OFFER</div>
            <div class="price-highlight" style="color:#4ade80;">PKR {low_est:,.0f}</div>
            <div class="sub-text">Quick Cash Trade-In</div>
        </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
        <div class="metric-card">
            <div class="sub-text">SHOWROOM ASKING PRICE</div>
            <div class="price-highlight" style="color:#facc15;">PKR {high_est:,.0f}</div>
            <div class="sub-text">Retail Listing Target</div>
        </div>
    """, unsafe_allow_html=True)

with k4:
    avg_model_price = df[df["Model"] == car_model]["Price_PKR"].mean()
    diff_pct = ((predicted_price - avg_model_price) / avg_model_price) * 100
    color_hex = "#38bdf8" if diff_pct >= 0 else "#f87171"
    st.markdown(f"""
        <div class="metric-card">
            <div class="sub-text">VS. MODEL AVERAGE</div>
            <div class="price-highlight" style="color:{color_hex};">{diff_pct:+.1f}%</div>
            <div class="sub-text">Avg: PKR {avg_model_price:,.0f}</div>
        </div>
    """, unsafe_allow_html=True)

st.write("")

# 6 Comprehensive Feature Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📉 Depreciation & AI Insights",
    "⚖️ Compare 2 Cars",
    "🏦 Bank EMI Calculator",
    "📂 Bulk Dealer Valuation",
    "🔍 Market Explorer",
    "📄 Valuation Certificate"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"5-Year Value Projection: {company} {car_model}")
        years_proj = list(range(year, min(2026, year + 6)))
        proj_prices = []
        for y in years_proj:
            p, _ = calculate_adjusted_price(company, car_model, y, mileage, engine, fuel, city, condition, transmission, owner)
            proj_prices.append(p)
        chart_df = pd.DataFrame({"Model Year": years_proj, "Projected Value (PKR)": proj_prices}).set_index("Model Year")
        st.line_chart(chart_df)
    with c2:
        st.subheader("AI Model Decision Drivers (Explainability)")
        rf_model = model.named_steps["randomforestregressor"]
        ohe_features = model.named_steps["columntransformer"].get_feature_names_out()
        importances = rf_model.feature_importances_
        feat_df = pd.DataFrame({"Feature": ohe_features, "Importance": importances}).sort_values("Importance", ascending=False).head(8)
        feat_df["Feature"] = feat_df["Feature"].str.replace("onehotencoder__", "").str.replace("remainder__", "")
        st.bar_chart(feat_df.set_index("Feature"))

with tab2:
    st.subheader("Side-by-Side Vehicle Comparison")
    comp_c1, comp_c2 = st.columns(2)
    with comp_c1:
        st.markdown("### Car A (Current Selection)")
        st.write(f"**Vehicle:** {company} {car_model} ({year})")
        st.write(f"**Specs:** {engine} CC | {transmission} | {fuel}")
        st.write(f"**Mileage & Grade:** {mileage:,} KM | {condition}")
        st.success(f"**Estimated Price:** PKR {predicted_price:,.0f}")
    with comp_c2:
        st.markdown("### Car B (Select Competitor)")
        b_comp = st.selectbox("Car B Company", sorted(df["Company"].unique()), key="b_comp")
        b_mod = st.selectbox("Car B Model", sorted(df[df["Company"] == b_comp]["Model"].unique()), key="b_mod")
        b_yr = st.slider("Car B Year", 2010, 2025, 2022, key="b_yr")
        b_km = st.number_input("Car B Mileage (KM)", 1000, 250000, 35000, step=1000, key="b_km")
        b_eng = int(df[df["Model"] == b_mod]["Engine_CC"].iloc[0])
        b_price, _ = calculate_adjusted_price(b_comp, b_mod, b_yr, b_km, b_eng, "Petrol", city, "Minor Touchups (8.5/10)", "Automatic", "1st Owner")
        st.info(f"**Estimated Price:** PKR {b_price:,.0f}")
        diff_cars = predicted_price - b_price
        st.write(f"**Price Difference:** PKR {abs(diff_cars):,.0f} ({'Car A is costlier' if diff_cars > 0 else 'Car B is costlier'})")

with tab3:
    st.subheader(f"Auto Financing Plan for {company} {car_model} ({year})")
    f1, f2, f3 = st.columns(3)
    with f1:
        down_pct = st.slider("Down Payment (%)", 20, 70, 30)
    with f2:
        tenure_yrs = st.selectbox("Loan Tenure (Years)", [1, 2, 3, 4, 5], index=2)
    with f3:
        markup_rate = st.slider("Annual Bank Markup (%)", 10.0, 24.0, 16.5, step=0.5)

    down_amt = predicted_price * (down_pct / 100)
    loan_principal = predicted_price - down_amt
    monthly_rate = (markup_rate / 100) / 12
    months = tenure_yrs * 12
    emi = (loan_principal * monthly_rate * ((1 + monthly_rate) ** months)) / (((1 + monthly_rate) ** months) - 1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Upfront Down Payment", f"PKR {down_amt:,.0f}")
    m2.metric("Financed Bank Amount", f"PKR {loan_principal:,.0f}")
    m3.metric("Monthly Installment (EMI)", f"PKR {emi:,.0f} / mo")

with tab4:
    st.subheader("Showroom Inventory Batch Valuation (Upload CSV)")
    st.markdown("Upload a CSV file with columns: `Company, Model, Year, Mileage, Engine_CC, Fuel_Type, City` to appraise multiple vehicles at once.")
    sample_csv = df.drop(columns=["Price_PKR"]).head(10).to_csv(index=False)
    st.download_button("⬇️ Download Sample Inventory CSV", data=sample_csv, file_name="sample_inventory.csv", mime="text/csv")

    uploaded_file = st.file_uploader("Upload Vehicle Inventory CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        batch_df["Predicted_Price_PKR"] = model.predict(batch_df[["Company", "Model", "Year", "Mileage", "Engine_CC", "Fuel_Type", "City"]]).round(-3)
        st.dataframe(batch_df, use_container_width=True)
        st.download_button("⬇️ Download Appraised Inventory CSV", data=batch_df.to_csv(index=False), file_name="appraised_cars.csv", mime="text/csv")

with tab5:
    st.subheader("Used Car Market Database Explorer")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        sel_cities = st.multiselect("Filter by City", sorted(df["City"].unique()), default=sorted(df["City"].unique()))
    with f_col2:
        max_budget = st.slider("Maximum Budget (PKR)", 1000000, 25000000, 8500000, step=250000)
    filtered_market = df[(df["City"].isin(sel_cities)) & (df["Price_PKR"] <= max_budget)]
    st.write(f"Showing **{len(filtered_market)}** matching vehicles in dataset:")
    st.dataframe(filtered_market, use_container_width=True)

with tab6:
    st.subheader("Official AI Inspection & Valuation Certificate")
    cert_text = f"""
====================================================================
           CARPRICE AI PRO - OFFICIAL VALUATION CERTIFICATE
====================================================================
Certificate ID   : CPAI-{datetime.now().strftime('%Y%m%d%H%M')}
Generated On     : {datetime.now().strftime('%d %B %Y, %I:%M %p')}
--------------------------------------------------------------------
VEHICLE DETAILS
  Make & Model   : {company} {car_model} ({year})
  Engine & Fuel  : {engine} CC | {fuel} | {transmission}
  Odometer       : {mileage:,} KM
  Condition      : {condition}
  Ownership      : {owner}
  Registration   : {city}
--------------------------------------------------------------------
AI VALUATION SUMMARY
  Fair Market Value      : PKR {predicted_price:,.0f}
  Quick Dealer Trade-In  : PKR {low_est:,.0f}
  Showroom Retail Target : PKR {high_est:,.0f}
  Valuation Engine       : Random Forest Regressor + Inspection Rules
====================================================================
Verified by CarPrice AI Pro | Abdul Mateen (F25BDOCS1M01216)
Department of Computer Science - Section 5M
====================================================================
"""
    st.code(cert_text, language="text")
    st.download_button(
        label="⬇️ Download Official Certificate (.txt)",
        data=cert_text,
        file_name=f"CarPriceAI_Certificate_{company}_{car_model}_{year}.txt",
        mime="text/plain"
    )
