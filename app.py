# app.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
from pathlib import Path
from functools import lru_cache

app = Flask(__name__)
print("trigger deploy")

# CSV path: use env var if provided, otherwise a relative data/ file
DEFAULT_CSV = Path(__file__).parent / "data" / "wetogether_trips_3cities.csv"
CSV_PATH = Path(os.environ.get("WETOGETHER_CSV_PATH", DEFAULT_CSV))

# ------------------ Helpers: CSV load + parsing ------------------ #
def _read_csv_try(path):
    """Try reading CSV with utf-8 then fallback to latin1."""
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_csv(path, encoding="latin1")

@lru_cache(maxsize=1)
def load_csv(path=CSV_PATH):
    """Load CSV and normalize column names and city values."""
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        df = _read_csv_try(p)
    except Exception:
        return pd.DataFrame()

    # normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # convert object columns to string and fillna
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna("").astype(str)

    # normalize city into a helper column 'city_normal'
    if 'city' in df.columns:
        df['city_normal'] = df['city'].astype(str).str.strip().str.replace(r'\s+', ' ', regex=True).str.lower()
    else:
        df['city_normal'] = ''

    return df

def try_parse_cost_str(s):
    """Robustly parse a cost string to float or np.nan.
       Handles commas, currency symbols, ranges like '300-500', 'Free' etc."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if s == '' or s.lower() in ('free', 'na', 'n/a'):
        return np.nan
    # ranges: take the lower bound
    if '-' in s:
        s = s.split('-', 1)[0].strip()
    # replace unicode minus/dashes with normal hyphen then remove non-numeric except dot
    cleaned = pd.Series([s]).str.replace(r'[^0-9.]', '', regex=True).iloc[0]
    try:
        return float(cleaned) if cleaned != '' else np.nan
    except Exception:
        return np.nan

def parse_costs(rows):
    rows = rows.copy()
    if 'cost' in rows.columns:
        rows['cost_num'] = rows['cost'].apply(try_parse_cost_str)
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
    """Format dataframe rows into list of dicts for rendering."""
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

# ------------------ Matching logic ------------------ #
def top_matches_for_budget(rows, budget_val, top_n=3, city_query=None):
    """
    Returns up to top_n formatted items best matching the budget.
    Preference:
     1) Numeric cost <= budget sorted descending (best utilization)
     2) If none, numeric costs closest to budget (by absolute difference)
     3) If no numeric costs, return top non-numeric rows for the city
    City matching (if city_query provided) should be applied before calling this.
    """
    if rows.empty:
        return []

    rows = parse_costs(rows)
    numeric = rows[rows['cost_num'].notna()].copy()
    if not numeric.empty:
        numeric['cost_num'] = numeric['cost_num'].astype(float)

    if not numeric.empty:
        within = numeric[numeric['cost_num'] <= float(budget_val)].copy()
        if not within.empty:
            within = within.sort_values('cost_num', ascending=False).head(top_n)
            return format_items(within)
        numeric = numeric.copy()
        numeric['diff'] = (numeric['cost_num'] - float(budget_val)).abs()
        closest = numeric.sort_values('diff', ascending=True).head(top_n)
        return format_items(closest)

    non_numeric = rows[rows['cost_num'].isna()].head(top_n)
    if not non_numeric.empty:
        return format_items(non_numeric, numeric_costs=False)

    return []

def get_suggested_cities(df):
    if df.empty or 'city_normal' not in df.columns:
        return []
    cities = df['city_normal'].fillna('').astype(str).str.strip()
    return sorted([c for c in cities.unique().tolist() if c != ''])

# ------------------ Routes ------------------ #
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/search", methods=["GET", "POST"])
def search():
    # reload CSV each request if you want fresh disk changes - clear cache first
    # load_csv.cache_clear()   # uncomment to always reload on disk changes
    df = load_csv()
    suggested_cities = get_suggested_cities(df)
    result_items = []
    selected_city = ''
    budget_input = ''

    if request.method == "POST":
        selected_city = safe_str(request.form.get("city_select") or request.form.get("destination") or '')
        budget_input = safe_str(request.form.get("budget") or '')

        # normalize and match city
        budget_val = None
        try:
            if budget_input != '':
                budget_val = float(budget_input)
        except Exception:
            budget_val = None

        if selected_city:
            # create mask: city_normal contains selected_city (partial, case-insensitive)
            if not df.empty and 'city_normal' in df.columns:
                q = selected_city.strip().lower()
                mask = df['city_normal'].astype(str).str.contains(q, na=False)
                city_rows = df[mask].copy()
            else:
                city_rows = pd.DataFrame()

            if budget_val is not None:
                result_items = top_matches_for_budget(city_rows, budget_val, top_n=3, city_query=selected_city)
            else:
                # show first 5 items for that city (non-numeric costs allowed)
                result_items = format_items(city_rows.head(5), numeric_costs=False) if not city_rows.empty else []

    return render_template("search.html",
                           suggested_cities=suggested_cities,
                           selected_city=selected_city,
                           budget_input=budget_input,
                           results=result_items)

# Debug route for quick inspection
@app.route("/_debug_csv")
def debug_csv():
    """Return quick diagnostics about the CSV contents - local only."""
    df = load_csv()
    info = {
        'csv_path': str(CSV_PATH),
        'loaded': not df.empty,
        'shape': df.shape if not df.empty else (0, 0),
        'columns': df.columns.tolist() if not df.empty else []
    }
    if not df.empty:
        sample = df.head(12).to_dict(orient='records')
        preview = []
        for r in sample:
            raw_city = r.get('city', '')
            raw_cost = r.get('cost', '')
            parsed_cost = try_parse_cost_str(raw_cost)
            preview.append({
                'raw_city': raw_city,
                'city_normal': r.get('city_normal', '') if 'city_normal' in r else '',
                'raw_cost': raw_cost,
                'parsed_cost_num': None if pd.isna(parsed_cost) else float(parsed_cost)
            })
        info['preview_first_12'] = preview
        # also show a small sample of unique cities
        info['unique_cities_sample'] = sorted(list(set([c for c in df['city_normal'].fillna('').astype(str).tolist() if c!=''])))[:30]
    return jsonify(info)

# ------------------ Run app ------------------ #
if __name__ == "__main__":
    # if you want automatic reload of CSV on each request, call load_csv.cache_clear() before load_csv()
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
