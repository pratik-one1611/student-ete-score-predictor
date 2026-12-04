import hashlib
import os
import sqlite3
from datetime import datetime
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="ETE Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- MODERN MOBILE-FIRST CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header {visibility: hidden;}

    .stApp {
        background-color: #F4F6F8;
        color: #111827;
    }
    .block-container {
        padding: 1rem 1rem 2.5rem 1rem;
        max-width: 920px;
    }

    /* Segmented Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E5E7EB;
        padding: 5px;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 1;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        font-weight: 600;
        font-size: 0.92rem;
        color: #4B5563;
        background-color: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1B4332 !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.07);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Inputs & Sliders */
    .stTextInput > div > div > input,
    .stSelectbox > div > div {
        border-radius: 10px !important;
        background-color: #FFFFFF !important;
        border: 1px solid #D1D5DB !important;
    }

    /* Primary Buttons */
    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.2rem;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.01em;
        width: 100%;
        box-shadow: 0 4px 12px rgba(27, 67, 50, 0.22);
        transition: all 0.2s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #143326 0%, #1B4332 100%);
        color: #FFFFFF;
        transform: translateY(-1px);
    }

    /* Bordered Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 16px !important;
        border: 1px solid #E5E7EB !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        padding: 0.4rem 0.6rem;
    }

    /* Custom HTML Components */
    .app-topbar {
        background: linear-gradient(135deg, #1E293B 0%, #1B4332 100%);
        color: #FFFFFF;
        padding: 1.15rem 1.3rem;
        border-radius: 18px;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 6px 20px rgba(30, 41, 59, 0.14);
    }
    .user-info {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .avatar-circle {
        width: 44px;
        height: 44px;
        border-radius: 50%;
        background-color: rgba(255, 255, 255, 0.16);
        border: 1.5px solid rgba(255, 255, 255, 0.35);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1rem;
        color: #FFFFFF;
        flex-shrink: 0;
    }
    .user-name {
        font-size: 1.1rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }
    .user-sub {
        font-size: 0.8rem;
        color: #CBD5E1;
        margin: 2px 0 0 0;
    }

    /* KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
        gap: 12px;
        margin: 0.8rem 0 1.2rem 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 1rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #6B7280;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #111827;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #6B7280;
        margin-top: 4px;
    }

    /* Subject Score Card */
    .subj-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 16px;
        padding: 1.05rem 1.15rem;
        margin-bottom: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .subj-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .subj-title {
        font-weight: 700;
        font-size: 1rem;
        color: #111827;
    }
    .status-pill {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .prog-track {
        width: 100%;
        height: 8px;
        background: #E5E7EB;
        border-radius: 999px;
        overflow: hidden;
        margin: 8px 0;
    }
    .prog-fill {
        height: 100%;
        border-radius: 999px;
    }
    .subj-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        color: #4B5563;
    }

    /* Study Plan Card */
    .plan-card {
        background: #FFFFFF;
        border-left: 4px solid #1B4332;
        border-top: 1px solid #E5E7EB;
        border-right: 1px solid #E5E7EB;
        border-bottom: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 10px;
    }
    .plan-card.warn { border-left-color: #C85A32; }
    .plan-card.danger { border-left-color: #DC2626; }
    .unit-badge {
        display: inline-block;
        background: #F3F4F6;
        color: #1F2937;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 8px;
        margin: 4px 4px 0 0;
        border: 1px solid #E5E7EB;
    }

    /* Auth Hero */
    .auth-hero {
        text-align: center;
        padding: 1.8rem 1rem 1rem 1rem;
    }
    .auth-badge {
        display: inline-block;
        background: #E8F3EE;
        color: #1B4332;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .auth-hero h1 {
        font-size: 1.75rem;
        font-weight: 800;
        color: #111827;
        margin: 0;
    }
    .auth-hero p {
        color: #6B7280;
        font-size: 0.9rem;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)

# --- DATABASE SETUP (SQLITE) ---
DB_PATH = "users_data.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            roll_no TEXT NOT NULL,
            password_hash TEXT NOT NULL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            target_goal TEXT NOT NULL,
            math_score REAL,
            pslb_score REAL,
            bee_score REAL,
            total_score REAL,
            backlogs INTEGER
        )
    """)
    conn.commit()
    conn.close()


def hash_pw(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def create_user(username: str, full_name: str, roll_no: str, password: str) -> bool:
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "INSERT INTO users (username, full_name, roll_no, password_hash) VALUES (?, ?, ?, ?)",
            (username.strip().lower(), full_name.strip(), roll_no.strip().upper(), hash_pw(password)),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False


def verify_user(username: str, password: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT username, full_name, roll_no FROM users WHERE username = ? AND password_hash = ?",
        (username.strip().lower(), hash_pw(password)),
    )
    row = c.fetchone()
    conn.close()
    return row


def save_prediction(username, target_goal, math_s, pslb_s, bee_s, total_s, backlogs):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        """INSERT INTO history
        (username, timestamp, target_goal, math_score, pslb_score, bee_score, total_score, backlogs)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            username,
            datetime.now().strftime("%d %b, %I:%M %p"),
            target_goal,
            round(math_s, 1),
            round(pslb_s, 1),
            round(bee_s, 1),
            round(total_s, 1),
            backlogs,
        ),
    )
    conn.commit()
    conn.close()


def get_user_history(username: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df_hist = pd.read_sql_query(
        """SELECT timestamp AS 'Date', target_goal AS 'Goal',
                  math_score AS 'Math 1', pslb_score AS 'PSLB',
                  bee_score AS 'BEE', total_score AS 'Total (/180)',
                  backlogs AS 'Backlogs'
           FROM history WHERE username = ? ORDER BY id DESC LIMIT 10""",
        conn,
        params=(username,),
    )
    conn.close()
    return df_hist


init_db()

if "user" not in st.session_state:
    st.session_state.user = None

# ==============================================================================
# AUTH SCREEN (LOGIN / SIGNUP)
# ==============================================================================
if st.session_state.user is None:
    st.markdown("""
    <div class="auth-hero">
        <span class="auth-badge">ZCOER · DEPT. OF AIML</span>
        <h1>🎓 ETE Score Predictor</h1>
        <p>Forecast your Sem 1 marks and get a unit-by-unit study plan.</p>
    </div>
    """, unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 2.2, 1])
    with center_col:
        with st.container(border=True):
            auth_tab1, auth_tab2 = st.tabs(["Sign In", "Create Account"])

            with auth_tab1:
                with st.form("login_form", border=False):
                    l_user = st.text_input("Username", placeholder="Enter your username")
                    l_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                    l_btn = st.form_submit_button("Sign In")
                    if l_btn:
                        user_row = verify_user(l_user, l_pass)
                        if user_row:
                            st.session_state.user = {
                                "username": user_row[0],
                                "full_name": user_row[1],
                                "roll_no": user_row[2],
                            }
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")

            with auth_tab2:
                with st.form("signup_form", border=False):
                    s_name = st.text_input("Full Name", placeholder="e.g. Pratik Kendre")
                    s_roll = st.text_input("Roll Number", placeholder="e.g. AM2135")
                    s_user = st.text_input("Username", placeholder="e.g. pratik")
                    s_pass = st.text_input("Password", type="password", placeholder="Min 4 characters")
                    s_btn = st.form_submit_button("Create Account")
                    if s_btn:
                        if not (s_name and s_roll and s_user and len(s_pass) >= 4):
                            st.warning("Fill all fields (password must be 4+ characters).")
                        elif create_user(s_user, s_name, s_roll, s_pass):
                            st.success("Account created! Switch to **Sign In** to continue.")
                        else:
                            st.error("Username already taken. Try another.")
    st.stop()

# ==============================================================================
# LOGGED-IN DASHBOARD
# ==============================================================================
user = st.session_state.user
initials = "".join(part[0].upper() for part in user["full_name"].split()[:2]) or "ST"

# Top App Bar + Quick Logout
top_left, top_right = st.columns([5, 1.2], vertical_alignment="center")
with top_left:
    st.markdown(f"""
    <div class="app-topbar">
        <div class="user-info">
            <div class="avatar-circle">{initials}</div>
            <div>
                <p class="user-name">{user['full_name']}</p>
                <p class="user-sub">Roll No: {user['roll_no']} &nbsp;·&nbsp; Sem 1 ETE Planner</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with top_right:
    if st.button("Logout", key="top_logout"):
        st.session_state.user = None
        st.rerun()

if not os.path.exists("sem1_ete_data.csv"):
    st.error("Dataset `sem1_ete_data.csv` not found! Make sure it is in your project folder.")
    st.stop()

df = pd.read_csv("sem1_ete_data.csv")
SUBJECTS = ["Math 1", "PSLB", "BEE"]
FEATURES = ["Unit1_Hours", "Unit2_Hours", "Unit3_Hours", "Unit4_Hours"]

# Sidebar (for viva hyperparameter demo)
st.sidebar.markdown(f"### 👤 {user['full_name']}")
st.sidebar.caption(f"Roll No: {user['roll_no']} | @{user['username']}")
st.sidebar.divider()
st.sidebar.header("⚙️ Model Settings")
n_estimators = st.sidebar.slider("n_estimators (Trees)", 10, 200, 100, 10)
max_depth = st.sidebar.slider("max_depth", 2, 20, 10, 1)
min_samples_split = st.sidebar.slider("min_samples_split", 2, 20, 5, 1)


@st.cache_resource
def train_models(n_est, m_depth, m_split):
    trained = {}
    for subj in SUBJECTS:
        subj_df = df[df["Subject"] == subj]
        rf = RandomForestRegressor(
            n_estimators=n_est,
            max_depth=m_depth,
            min_samples_split=m_split,
            random_state=42,
        )
        rf.fit(subj_df[FEATURES], subj_df["ETE_Score"])
        trained[subj] = rf
    return trained


models = train_models(n_estimators, max_depth, min_samples_split)


def predict_subject_score(subject: str, hours: list[float]) -> float:
    row = pd.DataFrame([hours], columns=FEATURES)
    return float(models[subject].predict(row)[0])


def get_status_style(score: float):
    if score >= 45:
        return "Distinction", "#166534", "#DCFCE7", "#16A34A"
    if score >= 36:
        return "First Class", "#1E40AF", "#DBEAFE", "#2563EB"
    if score >= 24:
        return "Pass", "#9A3412", "#FFEDD5", "#EA580C"
    return "At-Risk", "#991B1B", "#FEE2E2", "#DC2626"


def recommend_study_hours(subject: str, current_hours: list[float], target_score: float):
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


# --- 2-TAB NAVIGATION ---
tab1, tab2 = st.tabs(["🎯 Predictor & Study Plan", "📊 4-Year Analytics"])

with tab1:
    with st.form("all_subjects_form", border=False):
        with st.container(border=True):
            target_label = st.selectbox(
                "🎯 Select Your Target Grade",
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
        subj_icons = {"Math 1": "📐", "PSLB": "💻", "BEE": "⚡"}

        for idx, subj in enumerate(SUBJECTS):
            with cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{subj_icons[subj]} {subj}** *(hrs / unit)*")
                    u1 = st.slider("Unit 1", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u1")
                    u2 = st.slider("Unit 2", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u2")
                    u3 = st.slider("Unit 3", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u3")
                    u4 = st.slider("Unit 4", 0.0, 15.0, 6.0, 0.5, key=f"{subj}_u4")
                    student_inputs[subj] = [u1, u2, u3, u4]

        submitted = st.form_submit_button("🚀 Predict Score & Build Study Plan")

    if submitted:
        results = {}
        for subj in SUBJECTS:
            score = predict_subject_score(subj, student_inputs[subj])
            label, txt_c, bg_c, bar_c = get_status_style(score)
            results[subj] = {
                "score": score,
                "label": label,
                "txt_c": txt_c,
                "bg_c": bg_c,
                "bar_c": bar_c,
            }

        total_score = sum(r["score"] for r in results.values())
        overall_pct = (total_score / 180.0) * 100
        backlogs = sum(1 for r in results.values() if r["score"] < 24)
        overall_label, _, _, _ = get_status_style(total_score / 3.0)

        save_prediction(
            user["username"],
            target_label,
            results["Math 1"]["score"],
            results["PSLB"]["score"],
            results["BEE"]["score"],
            total_score,
            backlogs,
        )

        # KPI Cards
        backlog_color = "#DC2626" if backlogs > 0 else "#16A34A"
        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Total ETE</div>
                <div class="kpi-value">{total_score:.1f} <span style="font-size:0.9rem;color:#6B7280;">/ 180</span></div>
                <div class="kpi-sub">Combined Sem 1</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Percentage</div>
                <div class="kpi-value">{overall_pct:.1f}%</div>
                <div class="kpi-sub">{overall_label}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Backlogs</div>
                <div class="kpi-value" style="color:{backlog_color};">{backlogs} <span style="font-size:0.9rem;color:#6B7280;">/ 3</span></div>
                <div class="kpi-sub">{"Needs attention" if backlogs > 0 else "All clear"}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Subject Cards with Progress Bars
        st.markdown("#### 📚 Subject-Wise Breakdown")
        for subj in SUBJECTS:
            r = results[subj]
            hrs = student_inputs[subj]
            weakest_unit = f"Unit {hrs.index(min(hrs)) + 1}"
            pct_bar = min(100, max(0, (r["score"] / 60.0) * 100))
            st.markdown(f"""
            <div class="subj-card">
                <div class="subj-top">
                    <span class="subj-title">{subj_icons[subj]} {subj}</span>
                    <span class="status-pill" style="color:{r['txt_c']}; background:{r['bg_c']};">{r['label']}</span>
                </div>
                <div style="font-size:1.35rem; font-weight:800; color:#111827;">
                    {r['score']:.1f} <span style="font-size:0.85rem; font-weight:600; color:#6B7280;">/ 60 ({pct_bar:.0f}%)</span>
                </div>
                <div class="prog-track">
                    <div class="prog-fill" style="width:{pct_bar:.1f}%; background:{r['bar_c']};"></div>
                </div>
                <div class="subj-meta">
                    <span>Logged: <b>{sum(hrs):.1f} hrs</b></span>
                    <span>Weakest: <b>{weakest_unit}</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Study Plan Cards
        st.markdown(f"#### 🗓️ Action Plan for {target_label}")
        total_extra_hours = 0.0
        for subj in SUBJECTS:
            curr_score = results[subj]["score"]
            if curr_score >= target_score:
                st.markdown(f"""
                <div class="plan-card">
                    <b>✅ {subj}</b> — Already on track at <b>{curr_score:.1f}/60</b>. No extra hours needed.
                </div>
                """, unsafe_allow_html=True)
            else:
                added, projected = recommend_study_hours(subj, student_inputs[subj], target_score)
                extra_total = sum(added)
                total_extra_hours += extra_total
                badges = "".join(
                    f'<span class="unit-badge">Unit {i + 1}: +{added[i]:.0f}h</span>'
                    for i in range(4) if added[i] > 0
                )
                card_cls = "warn" if projected >= target_score else "danger"
                st.markdown(f"""
                <div class="plan-card {card_cls}">
                    <div><b>{subj}</b> · Add <b>+{extra_total:.0f} hrs</b> to reach <b>{projected:.1f} / 60</b></div>
                    <div style="margin-top:4px;">{badges}</div>
                </div>
                """, unsafe_allow_html=True)

        if total_extra_hours > 0:
            st.info(f"⏱️ **Total Extra Study Time Needed:** **{total_extra_hours:.0f} hours** across all subjects.")

    # Personal Saved History
    with st.expander("🕒 My Past Predictions", expanded=False):
        hist_df = get_user_history(user["username"])
        if hist_df.empty:
            st.caption("No saved predictions yet. Run a prediction above to start tracking your progress.")
        else:
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Average ETE Score by Subject (/60)**")
            subj_avg = df.groupby("Subject")["ETE_Score"].mean()
            st.bar_chart(subj_avg, color="#1B4332")

    with c2:
        with st.container(border=True):
            st.markdown("**Year-wise Average ETE Trend**")
            year_trend = df.groupby(["Batch_Year", "Subject"])["ETE_Score"].mean().unstack()
            year_trend.index = year_trend.index.astype(str)
            st.line_chart(year_trend)

    with st.container(border=True):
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
                "Highest": int(group["ETE_Score"].max()),
                "Lowest": int(group["ETE_Score"].min()),
                "Pass Rate (%)": f"{(group['ETE_Score'] >= 24).mean() * 100:.1f}%",
                "Distinction (%)": f"{(group['ETE_Score'] >= 45).mean() * 100:.1f}%",
            })

        st.dataframe(pd.DataFrame(yearly_rows), use_container_width=True, hide_index=True)