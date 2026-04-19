import streamlit as st
import joblib
import pandas as pd
import datetime
import requests

# --- 1. SET UP THE PAGE ---
st.set_page_config(page_title="Plant Outage Predictor", page_icon="⚡")
st.title("⚡ Plant Power Outage Dashboard")

# --- 2. LOAD THE AI MODELS ---
# This loads the "brains" you trained in Google Colab
@st.cache_resource
def load_models():
    dur_model = joblib.load('duration_model.joblib')
    next_model = joblib.load('next_outage_model.joblib')
    return dur_model, next_model

duration_model, next_outage_model = load_models()

# --- 3. GET LIVE WEATHER DATA ---
def get_current_weather():
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": 23.6253,
            "longitude": 90.5146,
            "current": ["temperature_2m", "relative_humidity_2m", "precipitation"],
            "timezone": "Asia/Dhaka"
        }
        response = requests.get(url, params=params)
        response.raise_for_status() # Checks for errors like the 403 block
        data = response.json()
        return data['current']['temperature_2m'], data['current']['relative_humidity_2m'], data['current']['precipitation']
    except Exception as e:
        # SAFETY NET: If the free API blocks the Cloud server, use these average backups
        return 30.0, 70.0, 0.0

temp, hum, precip = get_current_weather()

# Get current time clues
now = datetime.datetime.now()
hour_of_day = now.hour
day_of_week = now.weekday()
# --- 4. MAKE PREDICTIONS ---
# Predict Duration if an outage happened right now
dur_input = pd.DataFrame([[hour_of_day, day_of_week, temp, hum, precip]], 
                         columns=['Hour_of_Day', 'Day_of_Week', 'Temperature_C', 'Humidity_pct', 'Precipitation_mm'])
predicted_duration = duration_model.predict(dur_input)[0]

# Predict Time Until Next Outage
next_input = pd.DataFrame([[hour_of_day, day_of_week, temp, hum, precip, predicted_duration]], 
                          columns=['Hour_of_Day', 'Day_of_Week', 'Temperature_C', 'Humidity_pct', 'Precipitation_mm', 'Duration_Minutes'])
predicted_hours_until_next = next_outage_model.predict(next_input)[0]

# Calculate the exact predicted date/time for the next outage
predicted_next_time = now + datetime.timedelta(hours=predicted_hours_until_next)

# --- 5. DISPLAY DASHBOARD ---
st.header("🔮 Live Predictions")
col1, col2 = st.columns(2)

with col1:
    st.info("🕒 **Probable Next Outage**")
    st.subheader(predicted_next_time.strftime("%A, %I:%M %p"))
    st.write(f"*(in approx. {int(predicted_hours_until_next)} hours)*")

with col2:
    st.warning("⏱️ **Probable Duration**")
    st.subheader(f"{int(predicted_duration)} minutes")

st.markdown("---")
st.write(f"**Current Plant Conditions:** 🌡️ Temp: {temp}°C | 💧 Humidity: {hum}%")
st.markdown("---")

# --- 6. LOG NEW OUTAGE (DATA ENTRY) ---
st.header("📝 Log Actual Outage")
st.write("Responsible person: Input the actual outage details below to improve future predictions.")

with st.form("outage_form"):
    actual_start_date = st.date_input("Actual Start Date", now.date())
    actual_start_time = st.time_input("Actual Start Time", now.time())
    
    actual_end_date = st.date_input("Actual End Date", now.date())
    actual_end_time = st.time_input("Actual End Time", now.time())
    
    submitted = st.form_submit_button("Save Outage Data")
    
    if submitted:
        # Note: We will connect this to your Google Sheet in the final step!
        st.success("✅ Outage logged! (Google Sheets connection coming in next step)")
