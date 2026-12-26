
import streamlit as st
import pandas as pd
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
# LOAD DATA, MODEL AND SCALER
# ==========================================

try:
    df = pd.read_csv(CSV_PATH, index_col=0)

    model = joblib.load(MODEL_PATH)

    scaler = joblib.load(SCALER_PATH)

except FileNotFoundError as e:
    st.error(f"File not found: {e}")
    st.stop()


# ==========================================
# CUSTOMER SEGMENT MAPPING
# ==========================================

if "Cluster" not in df.columns or "Customer_Segments" not in df.columns:
    st.error("Your result CSV must contain Cluster and Customer_Segments columns.")
    st.stop()

segment_mapping = (
    df.drop_duplicates("Cluster")
    .set_index("Cluster")["Customer_Segments"]
    .to_dict()
)


# ==========================================
# APP TITLE
# ==========================================

st.title("Customer Segmentation using K-Means")

st.write(
    "Enter new customer RFM data manually or upload a CSV file "
    "to predict customer segments using the trained K-Means model."
)


# ==========================================
# MANUAL CUSTOMER DATA INPUT
# ==========================================

st.header("Add New Customer Data Manually")

with st.form("manual_customer_form"):

    customer_id = st.number_input(
        "Customer ID",
        min_value=1,
        step=1
    )

    recency = st.number_input(
        "Recency (Days)",
        min_value=0,
        value=30
    )

    frequency = st.number_input(
        "Frequency (Number of Purchases)",
        min_value=1,
        value=5
    )

    monetary = st.number_input(
        "Monetary (Total Spending)",
        min_value=0.0,
        value=1000.0,
        step=100.0
    )

    submit = st.form_submit_button("Predict Customer Segment")


if submit:

    new_customer = pd.DataFrame({
        "Recency": [recency],
        "Frequency": [frequency],
        "Monetary": [monetary]
    })

    scaled_data = scaler.transform(new_customer)

    predicted_cluster = model.predict(scaled_data)[0]

    predicted_segment = segment_mapping.get(
        predicted_cluster,
        "Unknown Segment"
    )

    st.success("Customer Segment Prediction Completed!")

    st.subheader("Prediction Result")

    st.write(f"**Customer ID:** {customer_id}")

    st.write(f"**Recency:** {recency}")

    st.write(f"**Frequency:** {frequency}")

    st.write(f"**Monetary:** {monetary}")

    st.info(f"**Predicted Cluster:** {predicted_cluster}")

    st.success(f"**Customer Segment:** {predicted_segment}")


# ==========================================
# CSV FILE UPLOAD
# ==========================================

st.divider()

st.header("Upload CSV File")

st.write(
    "Upload a CSV file containing Recency, Frequency, and Monetary columns."
)

uploaded_file = st.file_uploader(
    "Choose CSV File",
    type=["csv"]
)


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

            # Select RFM columns
            rfm_data = new_data[required_columns]

            # Scale new data using the saved scaler
            scaled_data = scaler.transform(rfm_data)

            # Predict clusters using saved K-Means model
            new_data["Cluster"] = model.predict(scaled_data)

            # Map clusters to customer segments
            new_data["Customer_Segments"] = (
                new_data["Cluster"].map(segment_mapping)
            )

            st.success("CSV Prediction Completed!")

            st.subheader("Predicted Customer Segments")

            st.dataframe(
                new_data,
                use_container_width=True
            )

            # Download prediction results
            csv = new_data.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Predicted CSV",
                data=csv,
                file_name="Predicted_Customer_Segments.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(f"Error processing CSV file: {e}")
