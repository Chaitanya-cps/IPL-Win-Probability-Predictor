import streamlit as st
import pickle
import pandas as pd

teams = [
'Sunrisers Hyderabad',
'Mumbai Indians',
'Royal Challengers Bangalore',
'Kolkata Knight Riders',
'Kings XI Punjab',
'Chennai Super Kings',
'Rajasthan Royals',
'Delhi Capitals'
]

cities = [
'Hyderabad', 'Rajkot', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata',
'Delhi', 'Chandigarh', 'Kanpur', 'Jaipur', 'Chennai', 'Cape Town',
'Port Elizabeth', 'Durban', 'Centurion', 'East London',
'Johannesburg', 'Kimberley', 'Bloemfontein', 'Ahmedabad',
'Cuttack', 'Nagpur', 'Dharamsala', 'Visakhapatnam', 'Pune',
'Raipur', 'Ranchi', 'Abu Dhabi', 'Sharjah', 'Mohali',
'Bengaluru'
]

# Load trained pipeline
pipe = pickle.load(open('pipe.pkl', 'rb'))

st.title("IPL Win Probability Predictor")

# Team selection
col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox('Select the Batting Team', sorted(teams))

with col2:
    bowling_team = st.selectbox("Select the Bowling Team", sorted(teams))

# City selection
city = st.selectbox("Match City", cities)

# Target input
target = st.number_input("Target")

# Match situation inputs
c3, c4, c5 = st.columns(3)

with c3:
    score = st.number_input("Score")

with c4:
    overs = st.number_input("Overs Completed")

with c5:
    wickets = st.number_input("Wickets Out")

# Prediction button
if st.button("Predict Probability"):

    run_left = target - score
    balls_left = 120 - (overs * 6)
    wickets_remaining = 10 - wickets

    # Avoid division errors
    if overs > 0:
        crr = score / overs
    else:
        crr = 0

    if balls_left > 0:
        rrr = (run_left * 6) / balls_left
    else:
        rrr = 0

    # Input dataframe
    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [city],
        'run_left': [run_left],
        'balls_left': [balls_left],
        'wickets': [wickets_remaining],
        'total_runs_x': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    # Prediction
    result = pipe.predict_proba(input_df)

    loss = result[0][0]
    win = result[0][1]

    st.markdown(batting_team + " Win Probability: " + str(round(win * 100)) + "%")
    st.markdown(bowling_team + " Win Probability: " + str(round(loss * 100)) + "%")