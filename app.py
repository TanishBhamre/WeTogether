from dotenv import load_dotenv
load_dotenv()
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from functools import lru_cache
from openai import OpenAI

trips = [
    {
        "id": "goa",
        "title": "Goa Youth Escape",
        "desc": "Beach parties • Water sports • Nightlife • Stay included",
        "price": 5999,
        "image": "https://images.unsplash.com/photo-1518509562904-e7ef99cdcc86",
        "views": 120,
        "rating": 4.8,
        "location": "Goa",
        "travelers": 180,
        "days": "3 Days"
    },
    {
        "id": "manali",
        "title": "Manali Adventure",
        "desc": "Snow mountains • Solang Valley • Trekking • Bonfire nights",
        "price": 8499,
        "image": "https://images.unsplash.com/photo-1509644851169-2acc08aa25b5",
        "views": 200,
        "rating": 4.7,
        "location": "Manali",
        "travelers": 140,
        "days": "5 Days"
    },
    {
        "id": "rishikesh",
        "title": "Rishikesh Adventure",
        "desc": "River rafting • Ganga aarti • Cliff jumping • Riverside camping",
        "price": 4999,
        "image": "https://images.unsplash.com/photo-1593693397690-362cb9666fc2",
        "views": 80,
        "rating": 4.6,
        "location": "Rishikesh",
        "travelers": 95,
        "days": "2 Days"
    }
]

app = Flask(__name__)
@app.route("/ai")
def ai_page():
    return render_template("ai.html")


@app.route("/gallery")
def gallery_page():
    return render_template("gallery.html")
print("WeTogether backend started...")

# BLOG PAGE
@app.route("/blog")
def blog_page():
    return render_template("blog.html")


# FAQ PAGE
@app.route("/faq")
def faq_page():
    return render_template("faq.html")

@app.route("/")
def home():

    trending = sorted(trips, key=lambda x: x["views"], reverse=True)[:3]

    return render_template(
        "home.html",
        trending=trending
    )

@app.route("/trips")
def trips_page():
    return render_template("trips.html", trips=trips)

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

DEFAULT_CSV = Path(__file__).parent / "data" / "wetogether_trips_3cities.csv"
CSV_PATH = Path(os.environ.get("WETOGETHER_CSV_PATH", DEFAULT_CSV))



def normalize_text(s):
    s = "" if pd.isna(s) else str(s)
    s = s.replace("\u00A0", " ").replace("\u200b", "")
    s = s.strip().lower()
    s = pd.Series([s]).str.replace(r"[^0-9a-z\s]", "", regex=True).iloc[0]
    s = pd.Series([s]).str.replace(r"\s+", " ", regex=True).iloc[0]
    return s


def try_read_csv(path):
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
        df = try_read_csv(p)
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
    if "cost" in rows.columns:
        rows["cost_num"] = rows["cost"].apply(try_parse_cost_str)
    else:
        rows["cost_num"] = np.nan
    return rows

def format_items(df_rows, numeric_costs=True):
    items = []
    for _, r in df_rows.iterrows():
        title = r.get("place") or r.get("title") or "Untitled"
        desc = r.get("description") or ""
        cost_val = r.get("cost_num") if numeric_costs else r.get("cost")
        items.append({
            "title": str(title),
            "cost": cost_val,
            "desc": str(desc)
        })
    return items


def top_matches_for_budget(rows, budget_val, top_n=3):
    if rows.empty:
        return []

    rows = parse_costs(rows)

    numeric = rows[rows["cost_num"].notna()].copy()

    if not numeric.empty:
        within = numeric[numeric["cost_num"] <= float(budget_val)]
        if not within.empty:
            within = within.sort_values("cost_num", ascending=False).head(top_n)
            return format_items(within)

        numeric["diff"] = (numeric["cost_num"] - float(budget_val)).abs()
        closest = numeric.sort_values("diff").head(top_n)
        return format_items(closest)

    return []


@app.route("/search", methods=["GET", "POST"])
def search():
    df = load_csv()
    results = []
    selected_city = ""
    budget_input = ""

    if request.method == "POST":
        selected_city = request.form.get("destination", "")
        budget_input = request.form.get("budget", "")

        try:
            budget_val = float(budget_input)
        except:
            budget_val = None

        if selected_city:
            q = normalize_text(selected_city)
            mask = df["city_normal"].str.contains(q, na=False)
            city_rows = df[mask]

            if budget_val:
                results = top_matches_for_budget(city_rows, budget_val)
            else:
                results = format_items(city_rows.head(5), numeric_costs=False)

    return render_template(
        "search.html",
        results=results,
        selected_city=selected_city,
        budget_input=budget_input
    )



@app.route("/api/ai-plan", methods=["POST"])
def ai_plan():

    data = request.json
    user_message = data.get("message", "")

    if not user_message:
        return jsonify({"error": "Message required"}), 400

    prompt = f"""
    You are a professional Indian travel planner.

    User request:
    {user_message}

    Extract:
    - origin
    - destination
    - number of days
    - budget (in INR)

    Create a detailed but concise travel plan.

    Return ONLY JSON in this format:

    {{
      "origin": "",
      "destination": "",
      "days": "",
      "budget": "",
      "overview": "",
      "itinerary": [],
      "budget_breakdown": {{}},
      "tips": []
    }}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert Indian travel planner."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=800
        )

        content = response.choices[0].message.content
        plan_json = json.loads(content)

        return jsonify(plan_json)

    except Exception as e:
        print("AI Error:", e)
        return jsonify({"error": "AI processing failed"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
