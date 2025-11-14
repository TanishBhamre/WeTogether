from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import os
import numpy as np

app = Flask(__name__)
print("trigger deploy")



CSV_PATH = r"C:\Users\ZEAL INSTITUTE\Downloads\WeTogether\wetogether_trips_3cities.csv"

def load_csv(path=CSV_PATH):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, encoding='latin1')

    df.columns = [c.strip().lower() for c in df.columns]

    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna('').astype(str)
    return df

def parse_costs(rows):
    """Add numeric column cost_num parsed from cost column (NaN if not parseable)."""
    rows = rows.copy()
    if 'cost' in rows.columns:
        rows['cost_num'] = pd.to_numeric(
            rows['cost'].astype(str).str.replace(r'[^0-9.]', '', regex=True),
            errors='coerce'
        )
    else:
        rows['cost_num'] = np.nan
    return rows

def safe_str(value):
    """Return trimmed string for any input (handles NaN/None)."""
    try:
        s = '' if pd.isna(value) else str(value)
    except Exception:
        s = str(value)
    return s.strip()

def format_items(df_rows, numeric_costs=True):
    """Return list of dict for rendering from dataframe rows (safe for NaN/non-strings)."""
    items = []
    for _, r in df_rows.iterrows():
        title = safe_str(r.get('title') or r.get('activity') or r.get('place') or r.get('name') or '')
        if title == '':
            title = safe_str(r.get('description')) or 'Untitled place'

        if numeric_costs and 'cost_num' in r.index and pd.notna(r['cost_num']):
            val = float(r['cost_num'])
            cost_val = int(val) if val.is_integer() else round(val, 2)
        else:
            raw_cost = safe_str(r.get('cost') or '')
            cost_val = raw_cost if raw_cost != '' else None

        desc = safe_str(r.get('description') or r.get('notes') or '')
        items.append({'title': title, 'cost': cost_val, 'desc': desc})
    return items

def top_matches_for_budget(rows, budget_val, top_n=3):
    """
    Returns a list of up to top_n rows that best match the budget.
    Preference:
      1) Rows with numeric cost_num <= budget, sorted descending by cost_num (best utilization).
      2) If none, rows with numeric cost_num closest to budget by absolute difference (ascending), take top_n.
    """
    if rows.empty:
        return []

    rows = parse_costs(rows)
    numeric = rows[rows['cost_num'].notna()].copy()
    numeric['cost_num'] = numeric['cost_num'].astype(float)

    within = numeric[numeric['cost_num'] <= float(budget_val)].copy()
    if not within.empty:
        within = within.sort_values('cost_num', ascending=False).head(top_n)
        return format_items(within)

    if not numeric.empty:
        numeric = numeric.copy()
        numeric['diff'] = (numeric['cost_num'] - float(budget_val)).abs()
        closest = numeric.sort_values('diff', ascending=True).head(top_n)
        return format_items(closest)

    non_numeric = rows[rows['cost_num'].isna()].head(top_n)
    if not non_numeric.empty:
        return format_items(non_numeric, numeric_costs=False)

    return []

def get_suggested_cities(df):
    if df.empty or 'city' not in df.columns:
        return []
    cities = df['city'].fillna('').astype(str).str.strip()
    return sorted([c for c in cities.unique().tolist() if c != ''])

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/search", methods=["GET", "POST"])
def search():
    df = load_csv()
    suggested_cities = get_suggested_cities(df)
    result_items = []
    selected_city = ''
    budget_input = ''

    if request.method == "POST":
        selected_city = safe_str(request.form.get("city_select") or request.form.get("destination") or '')
        budget_input = safe_str(request.form.get("budget") or '')

        budget_val = None
        try:
            if budget_input != '':
                budget_val = float(budget_input)
        except Exception:
            budget_val = None

        if selected_city:
            if not df.empty and 'city' in df.columns:
                city_col = df['city'].fillna('').astype(str).str.strip().str.lower()
                mask = city_col == selected_city.strip().lower()
                city_rows = df[mask].copy()
            else:
                city_rows = pd.DataFrame()

            if budget_val is not None:
                result_items = top_matches_for_budget(city_rows, budget_val, top_n=3)
            else:
                result_items = format_items(city_rows.head(5), numeric_costs=False) if not city_rows.empty else []

    return render_template("search.html",
                           suggested_cities=suggested_cities,
                           selected_city=selected_city,
                           budget_input=budget_input,
                           results=result_items)

if __name__ == "__main__":
    app.run(debug=True, port=5000)