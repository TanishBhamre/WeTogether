from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
from pathlib import Path
from functools import lru_cache

app = Flask(__name__)
print("trigger deploy")

DEFAULT_CSV = Path(__file__).parent / "data" / "wetogether_trips_3cities.csv"
CSV_PATH = Path(os.environ.get("WETOGETHER_CSV_PATH", DEFAULT_CSV))

def normalize_text(s):
    s = "" if pd.isna(s) else str(s)
    s = s.replace("\u00A0", " ").replace("\u200b", "")
    s = s.strip().lower()
    s = pd.Series([s]).str.replace(r"[^0-9a-z\s]", "", regex=True).iloc[0]
    s = pd.Series([s]).str.replace(r"\s+", " ", regex=True).iloc[0]
    return s

def _read_csv_try(path):
    try:
        return pd.read_csv(path)
    except:
        return pd.read_csv(path, encoding="latin1")

@lru_cache(maxsize=1)
def load_csv(path=CSV_PATH):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()

    try:
        df = _read_csv_try(p)
    except:
        return pd.DataFrame()

    df.columns = [c.strip().lower() for c in df.columns]

    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna("").astype(str)

    if "city" in df.columns:
        df["city_normal"] = df["city"].astype(str).apply(normalize_text)
    else:
        df["city_normal"] = ""

    if "place" not in df.columns:
        if "title" in df.columns:
            df["place"] = df["title"]
        elif "name" in df.columns:
            df["place"] = df["name"]
        else:
            df["place"] = df.iloc[:, 0].astype(str)

    df["place"] = df["place"].astype(str)
    df["place_clean"] = df["place"].apply(normalize_text)

    df = df.drop_duplicates(subset=["place_clean"], keep="first")

    return df

def try_parse_cost_str(s):
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if s == "" or s.lower() in ("free", "na", "n/a"):
        return np.nan
    if "-" in s:
        s = s.split("-", 1)[0].strip()
    cleaned = pd.Series([s]).str.replace(r"[^0-9.]", "", regex=True).iloc[0]
    try:
        return float(cleaned) if cleaned != "" else np.nan
    except:
        return np.nan

def parse_costs(rows):
    rows = rows.copy()
    rows["cost_num"] = rows["cost"].apply(try_parse_cost_str) if "cost" in rows.columns else np.nan
    return rows

def safe_str(v):
    try:
        s = "" if pd.isna(v) else str(v)
    except:
        s = str(v)
    return s.strip()

def format_items(df_rows, numeric_costs=True):
    items = []
    for _, r in df_rows.iterrows():
        title = safe_str(r.get("place") or r.get("title") or r.get("activity") or r.get("name"))
        if title == "":
            title = safe_str(r.get("description")) or "Untitled place"

        if numeric_costs and pd.notna(r.get("cost_num")):
            val = float(r["cost_num"])
            cost_val = int(val) if val.is_integer() else round(val, 2)
        else:
            raw = safe_str(r.get("cost"))
            cost_val = raw if raw != "" else None

        desc = safe_str(r.get("description") or r.get("notes"))
        items.append({"title": title, "cost": cost_val, "desc": desc})
    return items

def top_matches_for_budget(rows, budget_val, top_n=3):
    if rows.empty:
        return []

    rows = parse_costs(rows)

    if "place_clean" in rows.columns:
        rows = rows.drop_duplicates(subset=["place_clean"], keep="first")

    numeric = rows[rows["cost_num"].notna()].copy()
    if not numeric.empty:
        numeric["cost_num"] = numeric["cost_num"].astype(float)

        within = numeric[numeric["cost_num"] <= float(budget_val)].copy()
        if not within.empty:
            within = within.sort_values("cost_num", ascending=False).head(top_n)
            return format_items(within)

        numeric["diff"] = (numeric["cost_num"] - float(budget_val)).abs()
        closest = numeric.sort_values("diff").head(top_n)
        return format_items(closest)

    non_numeric = rows[rows["cost_num"].isna()].head(top_n)
    return format_items(non_numeric, numeric_costs=False) if not non_numeric.empty else []

def get_suggested_cities(df):
    if df.empty:
        return []
    cities = df["city_normal"].astype(str)
    return sorted([c for c in cities.unique() if c != ""])

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/search", methods=["GET", "POST"])
def search():
    df = load_csv()
    suggested_cities = get_suggested_cities(df)
    result_items = []
    selected_city = ""
    budget_input = ""

    if request.method == "POST":
        selected_city = safe_str(request.form.get("city_select") or request.form.get("destination"))
        budget_input = safe_str(request.form.get("budget"))

        try:
            budget_val = float(budget_input) if budget_input != "" else None
        except:
            budget_val = None

        if selected_city:
            q = normalize_text(selected_city)
            mask = df["city_normal"].astype(str).str.contains(q, na=False)
            city_rows = df[mask].copy()

            if budget_val is not None:
                result_items = top_matches_for_budget(city_rows, budget_val, 3)
            else:
                result_items = format_items(city_rows.head(5), numeric_costs=False)

    return render_template(
        "search.html",
        suggested_cities=suggested_cities,
        selected_city=selected_city,
        budget_input=budget_input,
        results=result_items
    )

@app.route("/_debug_csv")
def debug_csv():
    df = load_csv()
    return jsonify({
        "loaded": not df.empty,
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "sample": df.head(10).to_dict(orient="records")
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "False").lower() in ("1", "true")
    app.run(host="0.0.0.0", port=port, debug=debug)
