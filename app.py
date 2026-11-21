import os
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Sem 1 ETE Score Predictor", page_icon="🎓", layout="wide")

st.title("🎓 AI-Driven Student Academic Performance Prediction System")
st.caption("AIML Department | Sem 1 ETE Predictor (Math 1, PSLB, BEE) — Trained on 2022–2025 Batches")

if not os.path.exists("sem1_ete_data.csv"):
    st.error("Dataset not found! Run `python generate_data.py` in your terminal first.")
    st.stop()

df = pd.read_csv("sem1_ete_data.csv")
SUBJECTS = ["Math 1", "PSLB", "BEE"]
FEATURES = ["Unit1_Hours", "Unit2_Hours", "Unit3_Hours", "Unit4_Hours"]

# --- SIDEBAR: MODEL SETTINGS ---
st.sidebar.header("⚙️ Model Settings")
n_estimators = st.sidebar.slider("n_estimators (Trees)", 10, 200, 100, 10)
max_depth = st.sidebar.slider("max_depth", 2, 20, 10, 1)
min_samples_split = st.sidebar.slider("min_samples_split", 2, 20, 5, 1)

# --- TRAIN 3 DEDICATED RANDOM FOREST MODELS (ONE PER SUBJECT) ---
models = {}
for subj in SUBJECTS:
    subj_df = df[df["Subject"] == subj]
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42,
    )
    rf.fit(subj_df[FEATURES], subj_df["ETE_Score"])
    models[subj] = rf


def predict_subject_score(subject: str, hours: list[float]) -> float:
    row = pd.DataFrame([hours], columns=FEATURES)
    return float(models[subject].predict(row)[0])


def get_status(score: float):
    if score >= 45:
        return "Distinction", "green"
    if score >= 36:
        return "First Class", "blue"
    if score >= 24:
        return "Pass", "orange"
    return "At-Risk / Fail", "red"


def recommend_study_hours(subject: str, current_hours: list[float], target_score: float):
    """Simulates adding 1 hr at a time to the lowest-hour unit until target is met."""
    sim_hours = list(current_hours)
    added = [0.0, 0.0, 0.0, 0.0]
    pred = predict_subject_score(subject, sim_hours)

    while pred < target_score:
        eligible = [i for i in range(4) if sim_hours[i] < 15.0]
        if not eligible:
            break
        weakest_idx = min(eligible, key=lambda i: sim_hours[i])
        step = min(1.0, 15.0 - sim_hours[weakest_idx])
        sim_hours[weakest_idx] += step
        added[weakest_idx] += step
        pred = predict_subject_score(subject, sim_hours)

    return added, pred


# --- 2-TAB DASHBOARD ---
tab1, tab2 = st.tabs([
    "🎯 Full ETE Predictor & Study Plan",
    "📊 4-Year Analytics (2022–2025)",
])

with tab1:
    st.subheader("Enter Study Hours for All Subjects (0–15 hrs per Unit)")

    with st.form("all_subjects_form"):
        target_label = st.selectbox(
            "🎯 Target Goal per Subject",
            ["Pass (24 / 60)", "First Class (36 / 60)", "Distinction (45 / 60)"],
            index=1,
        )
        target_map = {
            "Pass (24 / 60)": 24.0,
            "First Class (36 / 60)": 36.0,
            "Distinction (45 / 60)": 45.0,
        }
        target_score = target_map[target_label]

        cols = st.columns(3)
        student_inputs = {}

        for idx, subj in enumerate(SUBJECTS):
            with cols[idx]:
                st.markdown(f"### 📘 {subj}")
                u1 = st.slider(f"{subj} — Unit 1 (hrs)", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u1")
                u2 = st.slider(f"{subj} — Unit 2 (hrs)", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u2")
                u3 = st.slider(f"{subj} — Unit 3 (hrs)", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u3")
                u4 = st.slider(f"{subj} — Unit 4 (hrs)", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u4")
                student_inputs[subj] = [u1, u2, u3, u4]

        submitted = st.form_submit_button("🚀 Predict All Results & Generate Study Plan", use_container_width=True)

    if submitted:
        results = {}
        for subj in SUBJECTS:
            score = predict_subject_score(subj, student_inputs[subj])
            status, color = get_status(score)
            results[subj] = {"score": score, "status": status, "color": color}

        total_score = sum(r["score"] for r in results.values())
        overall_pct = (total_score / 180.0) * 100
        backlogs = sum(1 for r in results.values() if r["score"] < 24)
        overall_status, overall_color = get_status(total_score / 3.0)

        st.divider()
        st.subheader("📈 Overall Semester ETE Prediction")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total ETE Score", f"{total_score:.1f} / 180")
        m2.metric("Overall Percentage", f"{overall_pct:.1f}%")
        m3.metric("Predicted Backlogs", f"{backlogs} / 3")
        m4.markdown(f"**Overall Standing**\n\n:{overall_color}[**{overall_status}**]")

        st.subheader("📚 Subject-Wise Breakdown")
        scols = st.columns(3)
        for idx, subj in enumerate(SUBJECTS):
            r = results[subj]
            hrs = student_inputs[subj]
            weakest_unit = f"Unit {hrs.index(min(hrs)) + 1}"
            with scols[idx]:
                st.metric(f"{subj} Predicted ETE", f"{r['score']:.1f} / 60", f"{(r['score'] / 60) * 100:.1f}%")
                st.markdown(f"Status: :{r['color']}[**{r['status']}**] | Weakest: **{weakest_unit}**")

        st.divider()
        st.subheader(f"🗓️ Recommended Study Plan to Reach {target_label}")

        total_extra_hours = 0.0
        for subj in SUBJECTS:
            curr_score = results[subj]["score"]
            if curr_score >= target_score:
                st.success(f"**{subj}:** Already on track ({curr_score:.1f}/60) — no extra hours needed for {target_label}.")
            else:
                added, projected = recommend_study_hours(subj, student_inputs[subj], target_score)
                extra_total = sum(added)
                total_extra_hours += extra_total
                unit_breakdown = ", ".join(
                    f"Unit {i + 1}: +{added[i]:.0f} hrs" for i in range(4) if added[i] > 0
                )
                if projected >= target_score:
                    st.warning(
                        f"**{subj}:** Study **+{extra_total:.0f} more hours** ({unit_breakdown}) "
                        f"to raise your predicted score from **{curr_score:.1f}** to **{projected:.1f} / 60**."
                    )
                else:
                    st.error(
                        f"**{subj}:** Add **+{extra_total:.0f} more hours** ({unit_breakdown}) "
                        f"to maximize your predicted score up to **{projected:.1f} / 60**."
                    )

        if total_extra_hours > 0:
            st.info(f"⏱️ **Total Extra Study Time Needed Across All 3 Subjects:** **{total_extra_hours:.0f} hours**")
    else:
        st.info("👆 Adjust your study hours for all 3 subjects above and click **Predict All Results & Generate Study Plan** to see your prediction.")

with tab2:
    st.subheader("Historical Sem 1 Performance (2022–2025)")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Average ETE Score by Subject (out of 60)**")
        subj_avg = df.groupby("Subject")["ETE_Score"].mean()
        st.bar_chart(subj_avg)

    with c2:
        st.markdown("**Year-wise Average ETE Score Trend**")
        year_trend = df.groupby(["Batch_Year", "Subject"])["ETE_Score"].mean().unstack()
        year_trend.index = year_trend.index.astype(str)
        st.line_chart(year_trend)

    st.divider()
    st.markdown("**Year-Wise Student Performance Data (2022–2025)**")

    years = sorted(df["Batch_Year"].unique().tolist())
    selected_year = st.selectbox("Filter by Batch Year", ["All Years"] + years)

    filtered_df = df if selected_year == "All Years" else df[df["Batch_Year"] == selected_year]

    yearly_rows = []
    for (year, subj), group in filtered_df.groupby(["Batch_Year", "Subject"]):
        yearly_rows.append({
            "Batch Year": str(year),
            "Subject": subj,
            "Students": len(group),
            "Avg ETE (/60)": round(group["ETE_Score"].mean(), 1),
            "Highest Score": int(group["ETE_Score"].max()),
            "Lowest Score": int(group["ETE_Score"].min()),
            "Pass Rate (%)": f"{(group['ETE_Score'] >= 24).mean() * 100:.1f}%",
            "Distinction Rate (%)": f"{(group['ETE_Score'] >= 45).mean() * 100:.1f}%",
        })

    st.dataframe(pd.DataFrame(yearly_rows), use_container_width=True, hide_index=True)