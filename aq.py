# import streamlit as st
# import pickle 
# import pandas as pd
# model = pickle.load(open('AQI_model.pkl','rb'))
# scaler = pickle.load(open('scaler.pkl','rb'))
# df = pd.read_csv(r"C:\Users\anushka pandey\Desktop\Data Analytics\synthetic_aqi_dataset.csv")
# st.title("Air Quality Index(AQI) Prediction")
# st.write("This tool will help you to predict AQI of any city")
# city = st.text_input("Enter the city name(first letter of city name must be capital):")
# if st.button("Predict AQI"):
#     row = df[df['City'] == city]
#     if row.empty:
#         st.error(f" City'{city}'not found")
#     else:
#         pollutants = row[["PM2.5","PM10","NO2","SO2","CO","O3","NH3","Pb"]]
#         pollutants_scaled = scaler.transform(pollutants)
#         predicted_aqi = model.predict(pollutants_scaled)[0]
#         st.success(f" AQI for'{city}'is:'{predicted_aqi}")

# aq_fixed.py
import streamlit as st
import pickle
import pandas as pd
import os

st.title("Air Quality Index (AQI) Prediction")
st.write("This tool predicts AQI for a city using saved model and scaler.")

# recommended filenames (place these in the same folder as this script)
MODEL_FILE = "AQI_model.pkl"
SCALER_FILE = "scaler.pkl"
CSV_FILE = "synthetic_aqi_dataset.csv"  # put a copy in same folder or change path here

def load_pickle(path):
    if not os.path.exists(path):
        st.error(f"Required file not found: {path}")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

model = load_pickle(MODEL_FILE)
scaler = load_pickle(SCALER_FILE)

# only try to load csv if model and scaler exist (still optional)
if os.path.exists(CSV_FILE):
    df = pd.read_csv(CSV_FILE)
else:
    df = None

if df is None:
    st.warning("Dataset CSV not found in current folder. You can still enter pollutant values manually.")
    # optional: let user enter pollutant values manually
    city = st.text_input("Enter city name (optional):")
    st.info("If you want city lookup, add 'synthetic_aqi_dataset.csv' to the same folder as this script.")
else:
    st.write(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    city = st.text_input("Enter the city name (first letter is capital):")

if st.button("Predict AQI"):
    if model is None or scaler is None:
        st.error("Model or scaler is missing. Make sure AQI_model.pkl and scaler.pkl are in the app folder.")
    else:
        if df is None:
            st.error("csv dataset not loaded. Add the CSV to the folder or implement manual input.")
        else:
            # find row
            row = df[df['City'] == city]
            if row.empty:
                st.error(f"City '{city}' not found in dataset.")
            else:
                required_cols = ["PM2.5","PM10","NO2","SO2","CO","O3","NH3","Pb"]
                missing = [c for c in required_cols if c not in df.columns]
                if missing:
                    st.error("Dataset is missing required columns: " + ", ".join(missing))
                else:
                    pollutants = row[required_cols]
                    # ensure numeric and correct shape
                    try:
                        pollutants_scaled = scaler.transform(pollutants)
                        predicted_aqi = model.predict(pollutants_scaled)[0]
                        st.success(f"AQI for '{city}' is: {predicted_aqi}")
                    except Exception as e:
                        st.error("Prediction failed: " + str(e))
