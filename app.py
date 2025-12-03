import streamlit as st
import pandas as pd
import joblib

# 1. Load ALL Artifacts (Model, Scaler, and Encoders)
@st.cache_resource
def load_artifacts():
    model = joblib.load('customer_satisfaction_model.pkl')
    scaler = joblib.load('feature_scaler.pkl')
    le_gender = joblib.load('le_gender.pkl')
    le_cust = joblib.load('le_cust.pkl')
    le_travel = joblib.load('le_travel.pkl')
    return model, scaler, le_gender, le_cust, le_travel

try:
    model, scaler, le_gender, le_cust, le_travel = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Error loading files: {e}. Make sure all .pkl files are in the folder.")
    st.stop()

# 2. App Interface
st.title("✈️ Airline Satisfaction Predictor")

st.sidebar.header("Passenger Details")

# --- Dynamic Inputs using Loaded Encoders ---
# We use .classes_ to automatically get the list of options ["Female", "Male"], etc.
gender = st.sidebar.selectbox("Gender", le_gender.classes_)
customer_type = st.sidebar.selectbox("Customer Type", le_cust.classes_)
travel_type = st.sidebar.selectbox("Type of Travel", le_travel.classes_)
flight_class = st.sidebar.selectbox("Class", ["Business", "Eco", "Eco Plus"])

# --- Numerical Inputs ---
age = st.sidebar.slider("Age", 7, 85, 30)
flight_distance = st.sidebar.number_input("Flight Distance", min_value=0, value=1000)
wifi_service = st.sidebar.slider("Wi-Fi Service (0-5)", 0, 5, 3)
online_boarding = st.sidebar.slider("Online Boarding (0-5)", 0, 5, 3)
seat_comfort = st.sidebar.slider("Seat Comfort (0-5)", 0, 5, 3)
entertainment = st.sidebar.slider("In-flight Entertainment (0-5)", 0, 5, 3)

# Default values for other features to keep the form simple
st.sidebar.markdown("---")
default_rating = 3
departure_delay = 0
arrival_delay = 0

# 3. Preprocessing Function
def preprocess_input():
    # A. Use the loaded encoders to transform inputs
    gender_val = le_gender.transform([gender])[0]
    cust_type_val = le_cust.transform([customer_type])[0]
    travel_val = le_travel.transform([travel_type])[0]

    # B. Handle One-Hot Encoding for Class manually (since it was get_dummies)
    class_eco = 1 if flight_class == "Eco" else 0
    class_eco_plus = 1 if flight_class == "Eco Plus" else 0
    """converting categorical data into a numerical format that machine learning algorithms can process"""

    # C. Create DataFrame
    data = {
        'Gender': [gender_val],
        'Customer Type': [cust_type_val],
        'Age': [age],
        'Type of Travel': [travel_val],
        'Flight Distance': [flight_distance],
        'Inflight wifi service': [wifi_service],
        'Departure/Arrival time convenient': [default_rating],
        'Ease of Online booking': [default_rating],
        'Gate location': [default_rating],
        'Food and drink': [default_rating],
        'Online boarding': [online_boarding],
        'Seat comfort': [seat_comfort],
        'Inflight entertainment': [entertainment],
        'On-board service': [default_rating],
        'Leg room service': [default_rating],
        'Baggage handling': [default_rating],
        'Checkin service': [default_rating],
        'Inflight service': [default_rating],
        'Cleanliness': [default_rating],
        'Departure Delay in Minutes': [departure_delay],
        'Arrival Delay in Minutes': [arrival_delay],
        'Class_Eco': [class_eco],
        'Class_Eco Plus': [class_eco_plus]
    }

    features = pd.DataFrame(data)

    # D. Scale Features
    cols_to_scale = features.columns[:-2]
    features[cols_to_scale] = scaler.transform(features[cols_to_scale])

    return features
"""to prevent features with large values from dominating algorithm"""

# 4. Prediction
if st.button("Predict"):
    processed_data = preprocess_input()
    prediction = model.predict(processed_data)
    prob = model.predict_proba(processed_data)

    st.subheader("Result")
    if prediction[0] == 1:
        st.success(f"Passenger is likely **SATISFIED** ({prob[0][1]*100:.1f}%)")
    else:
        st.error(f"Passenger is likely **NEUTRAL / DISSATISFIED** ({prob[0][0]*100:.1f}%)")
