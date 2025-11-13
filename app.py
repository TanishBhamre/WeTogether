from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import os

app = Flask(__name__)

# Path to your CSV file
CSV_PATH = r"C:\Users\ZEAL INSTITUTE\Downloads\wetogether_trips_3cities.csv"

def load_csv(path=CSV_PATH):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, encoding='latin1')
    # normalize columns
    df.columns = [c.strip().lower() for c in df.columns]
    # ensure string types for safe rendering
    for c in df.select_dtypes(include=['object']).columns:
        df[c] = df[c].astype(str)
    return df

def parse_costs(rows):
    """Add numeric column cost_num parsed from cost column (NaN if not parseable)."""
    if 'cost' in rows.columns:
        rows = rows.copy()
        rows['cost_num'] = pd.to_numeric(
            rows['cost'].astype(str).str.replace(r'[^0-9.]', '', regex=True),
            errors='coerce'
        )
    else:
        rows = rows.copy()
        rows['cost_num'] = pd.NA
    return rows

def format_items(df_rows, numeric_costs=True):
    """Return list of dict for rendering from dataframe rows."""
    items = []
    for _, r in df_rows.iterrows():
        title = (r.get('title') or r.get('activity') or r.get('place') or r.get('name') or '').strip()
        if title == '':
            title = r.get('description') or 'Untitled place'
        if numeric_costs and 'cost_num' in r.index and pd.notna(r['cost_num']):
            cost_val = int(float(r['cost_num']))
        else:
            cost_val = (r.get('cost') or '').strip() or None
        desc = (r.get('description') or r.get('notes') or '').strip()
        items.append({'title': title, 'cost': cost_val, 'desc': desc})
    return items

def top_matches_for_budget(rows, budget_val, top_n=3):
    """
    Returns a list of up to top_n rows that best match the budget.
    Preference:
      1) Rows with numeric cost_num <= budget, sorted descending by cost_num (best utilization).
      2) If none, rows with numeric cost_num closest to budget by absolute difference (ascending), take top_n.
    """
    rows = parse_costs(rows)
    numeric = rows[rows['cost_num'].notna()].copy()
    numeric['cost_num'] = numeric['cost_num'].astype(float)

    # Step 1: candidates with cost <= budget
    within = numeric[numeric['cost_num'] <= budget_val].copy()
    if not within.empty:
        within = within.sort_values('cost_num', ascending=False).head(top_n)
        return format_items(within)

    # Step 2: fallback - closest by absolute difference
    if not numeric.empty:
        numeric['diff'] = (numeric['cost_num'] - budget_val).abs()
        closest = numeric.sort_values('diff', ascending=True).head(top_n)
        return format_items(closest)

    # Step 3: if no numeric costs, try rows with cost text values (non-numeric)
    non_numeric = rows[rows['cost_num'].isna()].head(top_n)
    if not non_numeric.empty:
        return format_items(non_numeric, numeric_costs=False)

    return []

def get_suggested_cities(df):
    if df.empty or 'city' not in df.columns:
        return []
    return sorted(df['city'].dropna().astype(str).str.strip().unique().tolist())

@app.route("/")
def home():
    # simple landing page
    return render_template("home.html")

@app.route("/search", methods=["GET", "POST"])
def search():
    df = load_csv()
    suggested_cities = get_suggested_cities(df)
    result_items = None
    selected_city = ''
    budget_input = ''

    if request.method == "POST":
        selected_city = (request.form.get("city_select") or request.form.get("destination") or "").strip()
        budget_input = (request.form.get("budget") or "").strip()

        # validate budget
        budget_val = None
        try:
            if budget_input != '':
                budget_val = float(budget_input)
        except Exception:
            budget_val = None

        if selected_city and budget_val is not None:
            city_rows = df[df['city'].str.strip().str.lower() == selected_city.strip().lower()] if not df.empty and 'city' in df.columns else pd.DataFrame()
            result_items = top_matches_for_budget(city_rows, budget_val, top_n=3)

    return render_template("search.html",
                           suggested_cities=suggested_cities,
                           selected_city=selected_city,
                           budget_input=budget_input,
                           results=result_items)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
