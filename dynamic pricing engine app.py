import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Dynamic Pricing Engine",
    page_icon="💰",
    layout="wide"
)


# CUSTOM DESIGN

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: white;
}

h1 {
    color: #00D4FF;
    text-align: center;
}

h2, h3 {
    color: #00D4FF;
}

div[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# TITLE

st.title("💰 Dynamic Pricing Engine")

st.write(
    "AI-Based Smart Product Price Prediction System"
)

st.markdown("---")


# GENERATE DATASET

@st.cache_data
def generate_data():

    np.random.seed(42)

    size = 2000

    data = pd.DataFrame({

        "Base_Price": np.random.randint(100, 2000, size),

        "Competitor_Price": np.random.randint(100, 2000, size),

        "Demand": np.random.randint(20, 100, size),

        "Inventory": np.random.randint(5, 200, size),

        "Season": np.random.randint(1, 5, size),

        "Festival": np.random.randint(0, 2, size)

    })

    data["Actual_Price"] = (

        data["Base_Price"] *
        (1 + data["Demand"] / 200) *
        (1 + data["Festival"] * 0.1)

        - data["Inventory"] * 0.5

    )

    data["Actual_Price"] = data["Actual_Price"].clip(
        lower=50
    )

    return data


df = generate_data()


# MODEL TRAINING

features = [
    "Base_Price",
    "Competitor_Price",
    "Demand",
    "Inventory",
    "Season",
    "Festival"
]

X = df[features]

y = df["Actual_Price"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# RANDOM FOREST

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_prediction = rf_model.predict(X_test)

rf_error = mean_absolute_error(
    y_test, rf_prediction
)


# XGBOOST

xgb_model = XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    verbosity=0
)

xgb_model.fit(X_train, y_train)

xgb_prediction = xgb_model.predict(X_test)

xgb_error = mean_absolute_error(
    y_test, xgb_prediction
)


# SIDEBAR

st.sidebar.title("⚙️ Product Details")

base_price = st.sidebar.number_input(
    "Base Product Price",
    min_value=50,
    max_value=10000,
    value=500
)

competitor_price = st.sidebar.number_input(
    "Competitor Price",
    min_value=50,
    max_value=10000,
    value=550
)

demand = st.sidebar.slider(
    "Product Demand",
    1, 100, 70
)

inventory = st.sidebar.slider(
    "Available Stock",
    1, 500, 100
)

season = st.sidebar.selectbox(
    "Season",
    [1, 2, 3, 4]
)

festival = st.sidebar.selectbox(
    "Festival Offer",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)


# PREDICTION

st.subheader("📊 Product Price Prediction")

if st.button("🚀 Calculate Dynamic Price"):

    input_data = pd.DataFrame({

        "Base_Price": [base_price],

        "Competitor_Price": [competitor_price],

        "Demand": [demand],

        "Inventory": [inventory],

        "Season": [season],

        "Festival": [festival]

    })

    rf_price = rf_model.predict(input_data)[0]

    xgb_price = xgb_model.predict(input_data)[0]

    recommended_price = (rf_price + xgb_price) / 2

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Base Price",
            f"₹{base_price:.2f}"
        )

    with col2:

        st.metric(
            "Random Forest Price",
            f"₹{rf_price:.2f}"
        )

    with col3:

        st.metric(
            "XGBoost Price",
            f"₹{xgb_price:.2f}"
        )

    st.markdown("---")

    st.success(
        f"Recommended Dynamic Price: ₹{recommended_price:.2f}"
    )

    if recommended_price > base_price:

        st.info("📈 Suggested Action: Increase Price")

    elif recommended_price < base_price:

        st.warning("📉 Suggested Action: Decrease Price")

    else:

        st.info("Price remains unchanged")


# MODEL PERFORMANCE

st.markdown("---")

st.subheader("🤖 Machine Learning Model Performance")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Random Forest MAE",
        f"₹{rf_error:.2f}"
    )

with col2:

    st.metric(
        "XGBoost MAE",
        f"₹{xgb_error:.2f}"
    )


# DATASET

st.markdown("---")

st.subheader("📁 Sample Product Dataset")

st.dataframe(
    df.head(20),
    use_container_width=True
)


# FOOTER

st.markdown("---")

st.markdown(
    "<center>Developed using Python & Machine Learning</center>",
    unsafe_allow_html=True
)
