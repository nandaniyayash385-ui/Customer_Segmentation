
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "Customer_Segments_Result.csv"
MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "rfm_scaler.pkl"

# ==========================================
# CURRENCY SETTINGS
# ==========================================

currency_symbol = "£"

# ==========================================
# LOAD DATA, MODEL AND SCALER
# ==========================================

try:
    df = pd.read_csv(CSV_PATH)

    model = joblib.load(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

except FileNotFoundError as e:
    st.error(f"File not found: {e}")
    st.stop()

except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# ==========================================
# CUSTOMER SEGMENT MAPPING
# ==========================================

required_mapping_columns = [
    "Cluster",
    "Customer_Segments"
]

if not all(col in df.columns for col in required_mapping_columns):
    st.error(
        "Result CSV must contain Cluster and Customer_Segments columns."
    )
    st.stop()

segment_mapping = (
    df.drop_duplicates("Cluster")
    .set_index("Cluster")["Customer_Segments"]
    .to_dict()
)

# ==========================================
# APP TITLE
# ==========================================

st.title("👥 Customer Segmentation using K-Means")

st.write(
    "Enter new customer RFM data manually or upload a CSV file "
    "to predict customer segments using the trained K-Means model."
)

st.info(
    "All monetary inputs are entered directly in GBP (£)."
)

# ==========================================
# MANUAL CUSTOMER DATA INPUT
# ==========================================

st.header("📝 Add New Customer Data Manually")

with st.form("manual_customer_form"):

    customer_id = st.number_input(
        "Customer ID",
        min_value=1,
        value=1,
        step=1
    )

    recency = st.number_input(
        "Recency (Days)",
        min_value=0,
        value=30,
        step=1
    )

    frequency = st.number_input(
        "Frequency (Number of Purchases)",
        min_value=1,
        value=5,
        step=1
    )

    monetary = st.number_input(
        f"Monetary (Total Spending {currency_symbol})",
        min_value=0.0,
        value=500.0,
        step=50.0
    )

    submit = st.form_submit_button(
        "🔮 Predict Customer Segment"
    )

# ==========================================
# MANUAL PREDICTION
# ==========================================

if submit:

    new_customer = pd.DataFrame({
        "Recency": [recency],
        "Frequency": [frequency],
        "Monetary": [monetary]
    })

    try:

        log_data = np.log1p(new_customer)
        scaled_data = scaler.transform(log_data)

        predicted_cluster = model.predict(scaled_data)[0]

        predicted_segment = segment_mapping.get(
            predicted_cluster,
            "Unknown Segment"
        )

        st.success("Customer Segment Prediction Completed!")

        st.subheader("📊 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Customer ID",
                customer_id
            )

            st.metric(
                "Recency",
                f"{recency} Days"
            )

        with col2:
            st.metric(
                "Frequency",
                frequency
            )

            st.metric(
                "Monetary",
                f"{currency_symbol}{monetary:,.2f}"
            )

        st.info(
            f"Predicted Cluster: {predicted_cluster}"
        )

        st.success(
            f"Customer Segment: {predicted_segment}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ==========================================
# CSV FILE UPLOAD
# ==========================================

st.divider()

st.header("📂 Upload CSV File")

st.write(
    "Upload a CSV containing Recency, Frequency, and Monetary columns."
)

st.caption(
    "Monetary values in the uploaded file should be in GBP (£)."
)

uploaded_file = st.file_uploader(
    "Choose CSV File",
    type=["csv"]
)

# ==========================================
# CSV PREDICTION
# ==========================================

if uploaded_file is not None:

    try:

        new_data = pd.read_csv(uploaded_file)

        required_columns = [
            "Recency",
            "Frequency",
            "Monetary"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in new_data.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        else:

            # Validate numeric values
            rfm_data = new_data[required_columns].apply(
                pd.to_numeric,
                errors="coerce"
            )

            if rfm_data.isnull().any().any():

                st.error(
                    "RFM columns contain invalid or missing numeric values."
                )

            elif (rfm_data < 0).any().any():

                st.error(
                    "RFM values cannot be negative."
                )

            else:

                # Log-transform and scale RFM data
                log_data = np.log1p(rfm_data)
                scaled_data = scaler.transform(log_data)

                # Predict clusters
                new_data["Cluster"] = model.predict(
                    scaled_data
                )

                # Map customer segments
                new_data["Customer_Segments"] = (
                    new_data["Cluster"].map(segment_mapping)
                )

                st.success(
                    "CSV Prediction Completed!"
                )

                st.subheader(
                    "📊 Predicted Customer Segments"
                )

                st.dataframe(
                    new_data,
                    use_container_width=True
                )

                # Download results
                csv_data = new_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Predicted CSV",
                    data=csv_data,
                    file_name="Predicted_Customer_Segments.csv",
                    mime="text/csv"
                )

    except Exception as e:

        st.error(
            f"Error processing CSV file: {e}"
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Segmentation | Machine Learning Project | "
    "K-Means Clustering"
)
