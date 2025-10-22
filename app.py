from flask import Flask, render_template, request, make_response
import pandas as pd
import numpy as np
import io

app = Flask(__name__)

def to_float(x, default=None):
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default

def compute_stny(
    df: pd.DataFrame,
    stress_bps=300,
    default_vacancy=None,
    default_maint=None,
    default_mgmt=None,
    apply_overrides_globally=False,
    band_edges=(-0.02, 0.0, 0.02),
    decimals=2
) -> pd.DataFrame:
    out = df.copy()

    required_cols = [
        "purchase_price","annual_rent","vacancy_rate","maintenance_rate","management_fee_rate",
        "insurance_and_council_pa","strata_pa","other_fixed_pa","loan_amount","current_interest_rate"
    ]
    for c in required_cols:
        if c not in out.columns:
            out[c] = 0.0

    if apply_overrides_globally:
        if default_vacancy is not None:
            out["vacancy_rate"] = default_vacancy
        if default_maint is not None:
            out["maintenance_rate"] = default_maint
        if default_mgmt is not None:
            out["management_fee_rate"] = default_mgmt
    else:
        if default_vacancy is not None and "vacancy_rate" in out.columns:
            out["vacancy_rate"] = out["vacancy_rate"].fillna(default_vacancy)
        if default_maint is not None and "maintenance_rate" in out.columns:
            out["maintenance_rate"] = out["maintenance_rate"].fillna(default_maint)
        if default_mgmt is not None and "management_fee_rate" in out.columns:
            out["management_fee_rate"] = out["management_fee_rate"].fillna(default_mgmt)

    row_bps = out["stress_buffer_bps"] if "stress_buffer_bps" in out.columns else None
    if row_bps is not None and not apply_overrides_globally:
        out["stress_interest_rate"] = out["current_interest_rate"] + (row_bps.fillna(stress_bps) / 10000.0)
    else:
        out["stress_interest_rate"] = out["current_interest_rate"] + (stress_bps / 10000.0)

    out["effective_rent"] = out["annual_rent"] * (1 - out["vacancy_rate"])
    out["variable_costs"] = out["annual_rent"] * (out["maintenance_rate"] + out["management_fee_rate"])
    out["fixed_costs"] = out["insurance_and_council_pa"] + out["strata_pa"] + out["other_fixed_pa"]
    out["interest_stress"] = out["loan_amount"] * out["stress_interest_rate"]
    out["net_income_stress"] = out["effective_rent"] - out["variable_costs"] - out["fixed_costs"] - out["interest_stress"]
    out["STNY"] = np.where(out["purchase_price"] == 0, np.nan, out["net_income_stress"] / out["purchase_price"])
    out["STNY_percent"] = (out["STNY"] * 100).round(decimals)

    low, mid, high = band_edges
    bins = [-np.inf, low, mid, high, np.inf]
    labels = ["High negative cashflow risk", "Slightly negative/neutral", "Modest buffer", "Strong buffer"]
    out["STNY_band"] = pd.cut(out["STNY"], bins=bins, labels=labels).astype(str)

    return out

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

def _sample_dataframe():
    # Minimal, realistic sample dataset if user doesn't upload a CSV
    return pd.DataFrame([
        {
            "property_id": "P-101",
            "address": "1 Sample St",
            "purchase_price": 550000,
            "annual_rent": 32000,
            "vacancy_rate": 0.04,
            "maintenance_rate": 0.07,
            "management_fee_rate": 0.06,
            "insurance_and_council_pa": 2500,
            "strata_pa": 0,
            "other_fixed_pa": 1200,
            "loan_amount": 400000,
            "current_interest_rate": 0.055,
            "stress_buffer_bps": 250
        },
        {
            "property_id": "P-102",
            "address": "2 Example Ave",
            "purchase_price": 620000,
            "annual_rent": 36000,
            "vacancy_rate": 0.05,
            "maintenance_rate": 0.07,
            "management_fee_rate": 0.06,
            "insurance_and_council_pa": 2600,
            "strata_pa": 1200,
            "other_fixed_pa": 900,
            "loan_amount": 480000,
            "current_interest_rate": 0.052,
            "stress_buffer_bps": None
        },
        {
            "property_id": "P-103",
            "address": "3 Demo Rd",
            "purchase_price": 500000,
            "annual_rent": 30000,
            "vacancy_rate": 0.03,
            "maintenance_rate": 0.06,
            "management_fee_rate": 0.06,
            "insurance_and_council_pa": 2300,
            "strata_pa": 800,
            "other_fixed_pa": 700,
            "loan_amount": 350000,
            "current_interest_rate": 0.053
        }
    ])

@app.route("/upload", methods=["POST"])
def upload():
    # Read posted file if present, otherwise use sample
    use_sample = False
    file = request.files.get("file")
    if file and file.filename:
        df = pd.read_csv(file)
    else:
        use_sample = True
        df = _sample_dataframe()

    # Controls
    stress_bps = int(to_float(request.form.get("stress_bps"), 300))
    default_vacancy = to_float(request.form.get("default_vacancy"), None)
    default_maint = to_float(request.form.get("default_maint"), None)
    default_mgmt = to_float(request.form.get("default_mgmt"), None)
    apply_all = request.form.get("apply_all") == "on"
    decimals = int(to_float(request.form.get("decimals"), 2))

    # Band edges (percent -> decimal)
    edge_low = to_float(request.form.get("edge_low"), -2.0) / 100.0
    edge_mid = to_float(request.form.get("edge_mid"), 0.0) / 100.0
    edge_high = to_float(request.form.get("edge_high"), 2.0) / 100.0

    results = compute_stny(
        df,
        stress_bps=stress_bps,
        default_vacancy=default_vacancy,
        default_maint=default_maint,
        default_mgmt=default_mgmt,
        apply_overrides_globally=apply_all,
        band_edges=(edge_low, edge_mid, edge_high),
        decimals=decimals
    ).sort_values("STNY", ascending=False).reset_index(drop=True)

    # Display table and chart columns
    safe_id = results.get("property_id", pd.Series(range(len(results))))
    display_rows = results.assign(property_id=safe_id)[
        ["property_id", "address", "STNY_percent", "STNY_band"]
    ].fillna("")

    # Build CSV text for download
    csv_buf = io.StringIO()
    results.to_csv(csv_buf, index=False)
    csv_text = csv_buf.getvalue()

    # Chart data
    labels = display_rows["property_id"].astype(str).tolist()
    values = display_rows["STNY_percent"].astype(float).fillna(0).tolist()

    notice = "No CSV selected — using sample data." if use_sample else None

    return render_template(
        "results.html",
        table=display_rows.to_dict(orient="records"),
        labels=labels,
        values=values,
        csv_text=csv_text,
        notice=notice
    )

@app.route("/download_csv", methods=["POST"])
def download_csv():
    csv_text = request.form.get("csv_text", "")
    if not csv_text:
        return "No CSV to download", 400
    resp = make_response(csv_text)
    resp.headers["Content-Type"] = "text/csv"
    resp.headers["Content-Disposition"] = "attachment; filename=stny_results.csv"
    return resp

if __name__ == "__main__":
    app.run(debug=True)
