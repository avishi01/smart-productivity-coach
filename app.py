import os
import sqlite3
from datetime import datetime
from google import genai
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Smart Productivity Coach", layout="wide")

st.title("📊 Smart Productivity Coach")
st.caption("Track your habits, analyze patterns, and get AI insights")

st.markdown("---")

# ---------------- KEY MANAGEMENT ----------------
st.header("🔑 AI Setup")
api_key = st.text_input("Paste your Gemini API Key here:", type="password", help="Get a key from Google AI Studio")

# Initialize AI client in session state so it persists across screen recordings/reruns
if "ai_client" not in st.session_state:
    st.session_state.ai_client = None

if api_key:
    try:
        # Only initialize if not already connected to avoid redundant API overhead
        if st.session_state.ai_client is None:
            st.session_state.ai_client = genai.Client(api_key=api_key.strip())
            st.success("🔌 AI Client connected successfully!")
    except Exception as e:
        st.error(f"Error initializing AI Client: {e}")
else:
    st.session_state.ai_client = None
    st.info("💡 Drop your API key into the box above to activate the AI Coach feature.")

st.markdown("---")

# ---------------- DATABASE ----------------
conn = sqlite3.connect("tracker.db", check_same_thread=False)
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS tracker (
    date TEXT PRIMARY KEY,
    study_hours REAL,
    productivity INTEGER,
    tasks_done INTEGER
)
""")
conn.commit()

# ---------------- EMERGENCY RESET SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ App Controls")
    if st.button("🗑️ Reset All Data", type="secondary"):
        try:
            c.execute("DROP TABLE IF EXISTS tracker")
            conn.commit()
            st.success("Database cleared! Refreshing...")
            st.rerun()
        except Exception as e:
            st.error(f"Reset failed: {e}")

# ---------------- INPUT (FIXED: NO PRE-WRITTEN VALUES) ----------------
st.header("➕ Add Today’s Data")

col1, col2, col3 = st.columns(3)

with col1:
    study_hours = st.number_input("Study Hours", 0.0, 24.0, value=0.0, step=0.5)

with col2:
    productivity = st.slider("Productivity (0-10)", 0, 10, value=0)

with col3:
    tasks_done = st.number_input("Tasks Completed", 0, 100, value=0)

if st.button("Save Entry", type="primary"):
    c.execute("""
    INSERT OR REPLACE INTO tracker (date, study_hours, productivity, tasks_done)
    VALUES (?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d"),
        study_hours,
        productivity,
        tasks_done
    ))
    conn.commit()
    st.success("Saved successfully!")
    st.rerun()

# ---------------- LOAD DATA ----------------
df = pd.read_sql_query("SELECT * FROM tracker", conn)

if not df.empty:
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

# ---------------- DASHBOARD ----------------
if not df.empty:

    st.markdown("---")
    # ---------------- OVERVIEW ----------------
    st.header("📌 Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(df))
    c2.metric("Avg Study Hours", f"{df['study_hours'].mean():.1f} hrs")
    c3.metric("Avg Productivity", f"{df['productivity'].mean():.1f} / 10")

    st.markdown("---")

    # ---------------- ML MODEL ----------------
    st.header("🤖 ML Prediction")

    if len(df) > 3:
        feature_names = ["study_hours", "tasks_done"]
        X = df[feature_names]
        y = df["productivity"]

        model = LinearRegression()
        model.fit(X, y)

        ml_col1, ml_col2 = st.columns(2)
        with ml_col1:
            f1 = st.number_input("Planned Study Hours", 0.0, 24.0, 5.0, key="ml_h")
        with ml_col2:
            f2 = st.number_input("Planned Tasks", 0, 100, 10, key="ml_t")

        input_features = pd.DataFrame([[f1, f2]], columns=feature_names)
        pred = model.predict(input_features)[0]
        pred = max(0.0, min(10.0, pred))

        st.metric("Predicted Productivity Score", f"{pred:.2f}")
    else:
        st.info("Log at least 4 days of data to unlock ML predictions.")

    st.markdown("---")

    # ---------------- AI COACH ----------------
    st.header("🧠 AI Coach (Gemini)")

    if len(df) > 3:
        if st.session_state.ai_client:
            st.write("Click below to have the AI analyze your trends. (Saves your API limit!)")
            
            if st.button("🤖 Generate Coach Insights", type="secondary"):
                with st.spinner("Analyzing your habits..."):
                    try:
                        prompt = f"""
You are a strict but helpful productivity coach.

User stats:
- Avg Study Hours: {df["study_hours"].mean():.1f}
- Avg Productivity: {df["productivity"].mean():.1f}
- Avg Tasks: {df["tasks_done"].mean():.1f}

Give:
- 3 actionable improvements
- 1 short motivational line

Keep under 120 words.
"""
                        response = st.session_state.ai_client.models.generate_content(
                            model='gemini-2.5-flash',
                            contents=prompt,
                        )
                        st.info(response.text)

                    except Exception as e:
                        # Full traceback tracking in case something breaks while screen recording
                        import traceback
                        st.error(f"AI Generation Error: {type(e).__name__} - {str(e)}")
                        st.code(traceback.format_exc())
        else:
            st.warning("Please paste your API key in the 'AI Setup' section at the top of the page to unlock coaching insights.")
    else:
        needed = 4 - len(df)
        st.info(f"📈 Log {needed} more day(s) of data to unlock custom AI coaching insights.")

    st.markdown("---")

    # ---------------- INSIGHTS ----------------
    st.header("💡 Key Milestones")

    if len(df) > 1:
        best_day = df.loc[df["productivity"].idxmax()]
        worst_day = df.loc[df["productivity"].idxmin()]

        st.success(f"🔥 **Best Day:** {best_day['date'].strftime('%A, %b %d')} (Productivity: {best_day['productivity']}/10)")
        st.error(f"⚠️ **Worst Day:** {worst_day['date'].strftime('%A, %b %d')} (Productivity: {worst_day['productivity']}/10)")

    st.markdown("---")

    # ---------------- CHARTS ----------------
    st.header("📈 Visual Trends")

    fig = px.line(df, x="date", y=["study_hours", "productivity"], markers=True, title="Study Consistency & Focus Over Time")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True) 

    fig2 = px.scatter(df, x="study_hours", y="productivity", size="tasks_done", title="How Study Volume Impacts Core Focus")
    st.plotly_chart(fig2, use_container_width=True)

else:
    st.info("No data yet. Add entries to start tracking 🚀")

# Close the database connection cleanly at the end of the script execution loop
conn.close() 