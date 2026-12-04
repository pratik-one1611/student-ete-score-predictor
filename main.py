from contextlib import asynccontextmanager
from datetime import datetime
import hashlib
import os
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sem1_ete_data.csv"
DB_PATH = BASE_DIR / "users_data.db"
STATIC_DIR = BASE_DIR / "static"

SUBJECTS = ["Math 1", "PSLB", "BEE"]
FEATURES = ["Unit1_Hours", "Unit2_Hours", "Unit3_Hours", "Unit4_Hours"]

# In-memory state populated on startup
ml_models: Dict[str, RandomForestRegressor] = {}
dataset_df: Optional[pd.DataFrame] = None


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db_and_seed() -> None:
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            roll_no TEXT NOT NULL,
            password_hash TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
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
        """
    )

    # Pre-seed demo user if not exists
    existing_demo = cur.execute(
        "SELECT username FROM users WHERE username = ?", ("pratik",)
    ).fetchone()
    if not existing_demo:
        cur.execute(
            "INSERT INTO users (username, full_name, roll_no, password_hash) VALUES (?, ?, ?, ?)",
            ("pratik", "Pratik Kendre", "AM2135", hash_password("1234")),
        )

    # Pre-seed 3 realistic progressive history rows for demo user if none exist
    demo_hist_count = cur.execute(
        "SELECT COUNT(*) AS cnt FROM history WHERE username = ?", ("pratik",)
    ).fetchone()["cnt"]
    if demo_hist_count == 0:
        seed_rows = [
            ("pratik", "12 Nov, 06:15 PM", "Pass (24/60)", 21.5, 29.0, 23.0, 73.5, 2),
            ("pratik", "20 Nov, 04:40 PM", "First Class (36/60)", 32.0, 36.5, 33.5, 102.0, 0),
            ("pratik", "28 Nov, 08:10 PM", "Distinction (45/60)", 41.5, 44.0, 42.5, 128.0, 0),
        ]
        cur.executemany(
            """
            INSERT INTO history
            (username, timestamp, target_goal, math_score, pslb_score, bee_score, total_score, backlogs)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_rows,
        )

    conn.commit()
    conn.close()


def load_data_and_train_models() -> None:
    global dataset_df, ml_models
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    trained: Dict[str, RandomForestRegressor] = {}
    for subj in SUBJECTS:
        subj_df = df[df["Subject"] == subj]
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
        )
        rf.fit(subj_df[FEATURES], subj_df["ETE_Score"])
        trained[subj] = rf

    dataset_df = df
    ml_models = trained


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db_and_seed()
    load_data_and_train_models()
    yield


app = FastAPI(title="AI-Driven Student Academic Performance Prediction System", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Pydantic Schemas ---
class SignupRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=40)
    full_name: str = Field(..., min_length=2, max_length=80)
    roll_no: str = Field(..., min_length=2, max_length=20)
    password: str = Field(..., min_length=4, max_length=100)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class PredictRequest(BaseModel):
    username: str = Field(..., min_length=1)
    target_score: Optional[Union[float, str]] = "auto"
    inputs: Dict[str, List[float]]


# --- Helpers ---
def predict_subject_score(subject: str, hours: List[float]) -> float:
    row = pd.DataFrame([hours], columns=FEATURES)
    pred = float(ml_models[subject].predict(row)[0])
    return round(max(0.0, min(60.0, pred)), 1)


def get_status_label(score: float) -> str:
    if score >= 45.0:
        return "Distinction"
    if score >= 36.0:
        return "First Class"
    if score >= 24.0:
        return "Pass"
    return "At-Risk"


def get_target_goal_label(target_score: float) -> str:
    if target_score >= 45:
        return "Distinction (45/60)"
    if target_score >= 36:
        return "First Class (36/60)"
    if target_score >= 24:
        return "Pass (24/60)"
    return f"Custom ({int(round(target_score))}/60)"


def get_adaptive_target(score: float) -> tuple[float, str]:
    if score < 24.0:
        return 24.0, "Pass (24/60)"
    if score < 36.0:
        return 36.0, "First Class (36/60)"
    if score < 45.0:
        return 45.0, "Distinction (45/60)"
    return 45.0, "Distinction Achieved"


def run_what_if_planner(subject: str, current_hours: List[float], target_score: float) -> dict:
    sim_hours = [float(h) for h in current_hours]
    added = [0.0, 0.0, 0.0, 0.0]
    pred = predict_subject_score(subject, sim_hours)

    while pred < target_score:
        eligible = [i for i in range(4) if sim_hours[i] < 15.0]
        if not eligible:
            break
        lowest_idx = min(eligible, key=lambda i: sim_hours[i])
        step = min(1.0, 15.0 - sim_hours[lowest_idx])
        sim_hours[lowest_idx] = round(sim_hours[lowest_idx] + step, 1)
        added[lowest_idx] = round(added[lowest_idx] + step, 1)
        pred = predict_subject_score(subject, sim_hours)

    return {
        "added_hours": [round(x, 1) for x in added],
        "extra_total": round(sum(added), 1),
        "projected_score": round(pred, 1),
        "reachable": pred >= target_score,
    }


# --- Routes ---
@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


@app.post("/api/signup")
def signup(payload: SignupRequest):
    username = payload.username.strip().lower()
    full_name = payload.full_name.strip()
    roll_no = payload.roll_no.strip().upper()

    if not username or not full_name or not roll_no:
        raise HTTPException(status_code=400, detail="All fields are required.")

    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, full_name, roll_no, password_hash) VALUES (?, ?, ?, ?)",
            (username, full_name, roll_no, hash_password(payload.password)),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=409, detail="Username already exists. Please choose another.")
    conn.close()

    return {
        "username": username,
        "full_name": full_name,
        "roll_no": roll_no,
    }


@app.post("/api/login")
def login(payload: LoginRequest):
    username = payload.username.strip().lower()
    conn = get_db_connection()
    row = conn.execute(
        "SELECT username, full_name, roll_no FROM users WHERE username = ? AND password_hash = ?",
        (username, hash_password(payload.password)),
    ).fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    return {
        "username": row["username"],
        "full_name": row["full_name"],
        "roll_no": row["roll_no"],
    }


@app.post("/api/predict")
def predict(payload: PredictRequest):
    username = payload.username.strip().lower()
    if not ml_models:
        raise HTTPException(status_code=503, detail="ML models are not initialized.")

    for subj in SUBJECTS:
        if subj not in payload.inputs:
            raise HTTPException(status_code=400, detail=f"Missing input hours for {subj}.")
        hrs = payload.inputs[subj]
        if len(hrs) != 4:
            raise HTTPException(status_code=400, detail=f"{subj} must contain exactly 4 unit hour values.")
        for h in hrs:
            if h < 0 or h > 15:
                raise HTTPException(status_code=400, detail=f"Study hours for {subj} must be between 0 and 15.")

    is_auto = payload.target_score is None or (
        isinstance(payload.target_score, str) and payload.target_score.strip().lower() == "auto"
    )
    manual_target: Optional[float] = None
    if not is_auto:
        try:
            manual_target = float(payload.target_score)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="target_score must be 'auto' or a number between 0 and 60.")
        if manual_target < 0 or manual_target > 60:
            raise HTTPException(status_code=400, detail="target_score must be between 0 and 60.")

    subjects_result = {}
    study_plan = {}
    total_extra_hours = 0.0

    for subj in SUBJECTS:
        hrs = [round(float(h), 1) for h in payload.inputs[subj]]
        score = predict_subject_score(subj, hrs)
        status = get_status_label(score)
        pct = round((score / 60.0) * 100.0, 1)
        weakest_idx = min(range(4), key=lambda i: hrs[i])

        subjects_result[subj] = {
            "score": score,
            "max_score": 60,
            "percentage": pct,
            "status": status,
            "logged_hours": round(sum(hrs), 1),
            "weakest_unit": f"Unit {weakest_idx + 1}",
            "weakest_unit_hours": hrs[weakest_idx],
            "unit_hours": hrs,
        }

        if is_auto:
            subj_target, subj_target_label = get_adaptive_target(score)
        else:
            subj_target = manual_target
            subj_target_label = get_target_goal_label(manual_target)

        if score >= subj_target:
            study_plan[subj] = {
                "on_track": True,
                "subject_target_score": subj_target,
                "subject_target_label": subj_target_label,
                "added_hours": [0.0, 0.0, 0.0, 0.0],
                "extra_total": 0.0,
                "projected_score": score,
                "reachable": True,
            }
        else:
            plan = run_what_if_planner(subj, hrs, subj_target)
            total_extra_hours += plan["extra_total"]
            study_plan[subj] = {
                "on_track": False,
                "subject_target_score": subj_target,
                "subject_target_label": subj_target_label,
                **plan,
            }

    total_score = round(sum(subjects_result[s]["score"] for s in SUBJECTS), 1)
    overall_percentage = round((total_score / 180.0) * 100.0, 1)
    backlogs = sum(1 for s in SUBJECTS if subjects_result[s]["score"] < 24.0)
    overall_status = get_status_label(total_score / 3.0)
    if is_auto:
        distinction_reached = all(subjects_result[s]["score"] >= 45.0 for s in SUBJECTS) or total_score >= 135.0
        target_goal = "Goal Reached" if distinction_reached else "Adaptive Goal"
    else:
        target_goal = get_target_goal_label(manual_target)

    # Save to SQLite history
    conn = get_db_connection()
    timestamp = datetime.now().strftime("%d %b, %I:%M %p")
    conn.execute(
        """
        INSERT INTO history
        (username, timestamp, target_goal, math_score, pslb_score, bee_score, total_score, backlogs)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            username,
            timestamp,
            target_goal,
            subjects_result["Math 1"]["score"],
            subjects_result["PSLB"]["score"],
            subjects_result["BEE"]["score"],
            total_score,
            backlogs,
        ),
    )
    conn.commit()
    conn.close()

    return {
        "timestamp": timestamp,
        "target_score": "auto" if is_auto else manual_target,
        "target_goal": target_goal,
        "total_score": total_score,
        "max_total": 180,
        "overall_percentage": overall_percentage,
        "overall_status": overall_status,
        "backlogs": backlogs,
        "total_extra_hours": round(total_extra_hours, 1),
        "subjects": subjects_result,
        "study_plan": study_plan,
    }


@app.get("/api/history/{username}")
def get_history(username: str):
    uname = username.strip().lower()
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT id, timestamp, target_goal, math_score, pslb_score, bee_score, total_score, backlogs
        FROM history
        WHERE username = ?
        ORDER BY id DESC
        LIMIT 11
        """,
        (uname,),
    ).fetchall()
    conn.close()

    records = [dict(r) for r in rows]
    result = []
    for idx in range(min(10, len(records))):
        item = dict(records[idx])
        if idx + 1 < len(records):
            item["delta"] = round(item["total_score"] - records[idx + 1]["total_score"], 1)
        else:
            item["delta"] = None
        result.append(item)

    return {"username": uname, "history": result}


@app.get("/api/analytics")
def get_analytics(year: str = Query("All")):
    if dataset_df is None:
        raise HTTPException(status_code=503, detail="Dataset is not loaded.")

    df = dataset_df
    years = sorted([int(y) for y in df["Batch_Year"].unique()])

    # Subject averages across all years
    subject_averages = {}
    for subj in SUBJECTS:
        subj_mean = df[df["Subject"] == subj]["ETE_Score"].mean()
        subject_averages[subj] = round(float(subj_mean), 1)

    # Year-wise trend (2022-2025)
    trend_series = {subj: [] for subj in SUBJECTS}
    for y in years:
        for subj in SUBJECTS:
            mean_val = df[(df["Batch_Year"] == y) & (df["Subject"] == subj)]["ETE_Score"].mean()
            trend_series[subj].append(round(float(mean_val), 1))

    # Filtered summary table
    year_clean = year.strip()
    if year_clean.lower() == "all":
        filtered_df = df
    else:
        try:
            year_int = int(year_clean)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid year parameter. Use 'All' or a valid batch year.")
        if year_int not in years:
            raise HTTPException(status_code=400, detail=f"Year {year_int} not found in dataset.")
        filtered_df = df[df["Batch_Year"] == year_int]

    summary_table = []
    for (batch_year, subj), group in filtered_df.groupby(["Batch_Year", "Subject"]):
        summary_table.append(
            {
                "batch_year": int(batch_year),
                "subject": subj,
                "students": int(len(group)),
                "avg_ete": round(float(group["ETE_Score"].mean()), 1),
                "highest": int(group["ETE_Score"].max()),
                "lowest": int(group["ETE_Score"].min()),
                "pass_rate": round(float((group["ETE_Score"] >= 24).mean() * 100.0), 1),
                "distinction_rate": round(float((group["ETE_Score"] >= 45).mean() * 100.0), 1),
            }
        )

    # Sort consistently by batch year asc, then SUBJECTS order
    subj_order = {s: idx for idx, s in enumerate(SUBJECTS)}
    summary_table.sort(key=lambda r: (r["batch_year"], subj_order.get(r["subject"], 99)))

    return {
        "selected_year": year_clean,
        "available_years": [str(y) for y in years],
        "subject_averages": subject_averages,
        "year_trend": {
            "years": [str(y) for y in years],
            "series": trend_series,
        },
        "summary_table": summary_table,
    }
