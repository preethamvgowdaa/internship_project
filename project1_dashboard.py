"""Project 1: Medailockr Business Analytics Dashboard
Pipeline: raw (messy) platform booking data -> cleaning -> transformation -> KPIs -> trend analysis -> HTML dashboard.
Usage: python project1_dashboard.py [optional_raw_data.csv]
NOTE: the default data is SYNTHETIC (illustrative), modelled on Medailockr's service lines.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUT = Path("output_dashboard"); OUT.mkdir(exist_ok=True)

def inr(v):
    return f"₹{v/1e7:.2f} Cr" if v >= 1e7 else f"₹{v/1e5:.2f} L" if v >= 1e5 else f"₹{v:,.0f}"

# ---------------------------------------------------------------- 1. DATA
def generate_raw_data(n=6000, seed=42):
    """Synthetic, deliberately messy booking data for Medailockr's service lines."""
    rng = np.random.default_rng(seed)
    services = {"Instant Appointment": ("Consultations", 500, 380), "AI Virtual Consultation": ("Consultations", 300, 200),
                "Home Visit": ("Home Care", 1500, 1150), "Lab Test Booking": ("Diagnostics", 800, 600),
                "Skin Zone Analysis": ("Diagnostics", 250, 120), "Insurance Manager": ("Subscriptions", 199, 60),
                "Health Passport Premium": ("Subscriptions", 499, 150)}
    names = list(services)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    boost = 1 + 0.35 * dates.month.isin([6, 7, 8, 9])  # monsoon-season illness demand
    svc = rng.choice(names, n, p=[.25, .2, .1, .15, .12, .1, .08])
    df = pd.DataFrame({
        "booking_id": np.arange(1000, 1000 + n),
        "booking_date": dates,
        "user_id": rng.integers(1, 2500, n),
        "city": rng.choice(["Bengaluru", "Mumbai", "Delhi", "Hyderabad"], n, p=[.35, .25, .25, .15]),
        "service": svc,
        "category": [services[s][0] for s in svc],
        "quantity": np.maximum(1, (rng.poisson(1.3, n) * boost).astype(int)),
        "unit_price": [services[s][1] * rng.uniform(.95, 1.05) for s in svc],
        "unit_cost": [services[s][2] * rng.uniform(.95, 1.05) for s in svc],
        "discount": rng.choice([0, .05, .1, .15, .2], n, p=[.5, .2, .15, .1, .05]),
    })
    df["quantity"] = (df["quantity"] * (1 + (dates - dates.min()).days / 900)).round().astype(int)  # user growth
    df["booking_date"] = df["booking_date"].dt.strftime("%Y-%m-%d")
    idx = rng.choice(n, 300, replace=False); df.loc[idx, "booking_date"] = pd.to_datetime(df.loc[idx, "booking_date"]).dt.strftime("%d/%m/%Y")
    df.loc[rng.choice(n, 150, replace=False), "city"] = None
    df.loc[rng.choice(n, 200, replace=False), "city"] = df["city"].str.lower()
    df.loc[rng.choice(n, 120, replace=False), "discount"] = np.nan
    df.loc[rng.choice(n, 40, replace=False), "quantity"] = -1
    df.loc[rng.choice(n, 10, replace=False), "quantity"] = 500
    df = pd.concat([df, df.sample(80, random_state=1)], ignore_index=True)
    return df

# ---------------------------------------------------------------- 2. CLEANING
def clean(df):
    log = {"raw_rows": len(df)}
    df = df.drop_duplicates(); log["duplicates_removed"] = log["raw_rows"] - len(df)
    d1 = pd.to_datetime(df["booking_date"], format="%Y-%m-%d", errors="coerce")
    d2 = pd.to_datetime(df["booking_date"], format="%d/%m/%Y", errors="coerce")
    df["booking_date"] = d1.fillna(d2)
    log["bad_dates_dropped"] = int(df["booking_date"].isna().sum()); df = df.dropna(subset=["booking_date"])
    log["missing_city_filled"] = int(df["city"].isna().sum())
    df["city"] = df["city"].fillna("Unknown").str.strip().str.title()
    log["missing_discount_filled"] = int(df["discount"].isna().sum()); df["discount"] = df["discount"].fillna(0)
    log["invalid_quantity_removed"] = int((df["quantity"] <= 0).sum()); df = df[df["quantity"] > 0]
    cap = df["quantity"].quantile(.995)
    log["outliers_capped"] = int((df["quantity"] > cap).sum()); df["quantity"] = df["quantity"].clip(upper=cap)
    log["clean_rows"] = len(df)
    return df.reset_index(drop=True), log

# ---------------------------------------------------------------- 3. TRANSFORMATION
def transform(df):
    df["gross_sales"] = df["quantity"] * df["unit_price"]
    df["revenue"] = df["gross_sales"] * (1 - df["discount"])
    df["cost"] = df["quantity"] * df["unit_cost"]
    df["profit"] = df["revenue"] - df["cost"]
    df["month"] = df["booking_date"].dt.to_period("M").dt.to_timestamp()
    df["quarter"] = df["booking_date"].dt.to_period("Q").astype(str)
    df["year"] = df["booking_date"].dt.year
    return df

# ---------------------------------------------------------------- 4. KPIs
def kpis(df):
    monthly = df.groupby("month")["revenue"].sum()
    user_bookings = df.groupby("user_id")["booking_id"].nunique()
    return {
        "Total Revenue": inr(df.revenue.sum()),
        "Total Profit": inr(df.profit.sum()),
        "Profit Margin": f"{df.profit.sum() / df.revenue.sum():.1%}",
        "Bookings": f"{df.booking_id.nunique():,}",
        "Avg Booking Value": inr(df.revenue.sum() / df.booking_id.nunique()),
        "Active Users": f"{df.user_id.nunique():,}",
        "Repeat User Rate": f"{(user_bookings > 1).mean():.1%}",
        "Latest MoM Growth": f"{monthly.pct_change().iloc[-1]:+.1%}",
    }

# ---------------------------------------------------------------- 5. TREND ANALYSIS
def trend(df):
    m = df.groupby("month")["revenue"].sum().to_frame("revenue")
    m["ma3"] = m["revenue"].rolling(3).mean()
    x = np.arange(len(m)); slope, intercept = np.polyfit(x, m["revenue"], 1)
    m["trend"] = slope * x + intercept
    yoy = df.groupby("year")["revenue"].sum()
    monsoon = m[m.index.month.isin([6, 7, 8, 9])].revenue.mean() / m.revenue.mean()
    insights = [
        f"Revenue trend is {'upward' if slope > 0 else 'downward'}: about {inr(abs(slope))} per month.",
        f"Peak month: {m['revenue'].idxmax():%B %Y} ({inr(m['revenue'].max())}).",
        f"Monsoon season (Jun-Sep) averages {monsoon:.2f}x the monthly average: plan doctor capacity early.",
        f"Most profitable service: {df.groupby('service').profit.sum().idxmax()}.",
        f"Top city by revenue: {df.groupby('city').revenue.sum().idxmax()}.",
    ]
    if len(yoy) > 1:
        insights.append(f"Year-over-year revenue growth: {yoy.pct_change().iloc[-1]:+.1%}.")
    return m, insights

# ---------------------------------------------------------------- 6. DASHBOARD
def build_dashboard(df, k, m, insights):
    fig = make_subplots(rows=3, cols=2, vertical_spacing=.12, specs=[[{"colspan": 2}, None], [{}, {}], [{}, {}]],
        subplot_titles=("Monthly Revenue, 3-Month Moving Average & Trend", "Revenue by Service Category",
                        "Revenue by City", "Profit by Service", "Profit Margin by City x Category"))
    fig.add_bar(x=m.index, y=m.revenue, name="Revenue", marker_color="#93c5fd", row=1, col=1)
    fig.add_scatter(x=m.index, y=m.ma3, name="3-mo avg", line=dict(color="#1d4ed8", width=3), row=1, col=1)
    fig.add_scatter(x=m.index, y=m.trend, name="Linear trend", line=dict(color="#ef4444", dash="dash"), row=1, col=1)
    cat = df.groupby("category").revenue.sum().sort_values()
    fig.add_bar(x=cat.values, y=cat.index, orientation="h", marker_color="#6366f1", showlegend=False, row=2, col=1)
    city = df.groupby("city").revenue.sum()
    fig.add_bar(x=city.index, y=city.values, marker_color="#10b981", showlegend=False, row=2, col=2)
    top = df.groupby("service").profit.sum().sort_values()
    fig.add_bar(x=top.values, y=top.index, orientation="h", marker_color="#f59e0b", showlegend=False, row=3, col=1)
    hp = df.groupby(["city", "category"]).agg(p=("profit", "sum"), r=("revenue", "sum"))
    hm = (hp.p / hp.r).unstack()
    fig.add_heatmap(z=hm.values, x=hm.columns, y=hm.index, colorscale="Blues", text=np.round(hm.values * 100, 1),
                    texttemplate="%{text}%", showscale=False, row=3, col=2)
    fig.update_layout(height=1100, template="plotly_white", margin=dict(t=60, l=40, r=40, b=40), legend=dict(orientation="h", y=1.05))
    fig.update_yaxes(tickprefix="₹", row=1, col=1)
    cards = "".join(f"<div class='card'><div class='v'>{v}</div><div class='l'>{n}</div></div>" for n, v in k.items())
    ins = "".join(f"<li>{i}</li>" for i in insights)
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Medailockr Business Analytics Dashboard</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f1f5f9;margin:0;padding:24px;color:#0f172a}}
h1{{margin:0 0 4px}} .sub{{color:#64748b;margin-bottom:20px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}}
.card{{background:#fff;border-radius:12px;padding:18px;box-shadow:0 1px 4px #0001}}
.v{{font-size:26px;font-weight:700;color:#1d4ed8}} .l{{color:#64748b;font-size:13px;margin-top:4px}}
.box{{background:#fff;border-radius:12px;padding:18px;box-shadow:0 1px 4px #0001;margin-bottom:20px}}</style></head><body>
<h1>Medailockr: Business Analytics Dashboard</h1><div class='sub'>Platform bookings and revenue, {df.booking_date.min():%b %Y} to {df.booking_date.max():%b %Y} (illustrative data)</div>
<div class='grid'>{cards}</div><div class='box'>{fig.to_html(full_html=False, include_plotlyjs=True)}</div>
<div class='box'><h3>Key Insights</h3><ul>{ins}</ul></div></body></html>"""
    (OUT / "dashboard.html").write_text(html, encoding="utf-8")

def main():
    raw = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else generate_raw_data()
    raw.to_csv(OUT / "raw_data.csv", index=False)
    df, log = clean(raw); df = transform(df)
    df.to_csv(OUT / "cleaned_data.csv", index=False)
    k = kpis(df); m, insights = trend(df)
    build_dashboard(df, k, m, insights)
    doc = ["# Project 1: Medailockr Business Analytics Dashboard - Documentation\n", "## Data Cleaning Log"]
    doc += [f"- {a.replace('_', ' ').title()}: {b}" for a, b in log.items()]
    doc += ["\n## KPIs"] + [f"- {a}: {b}" for a, b in k.items()] + ["\n## Insights"] + [f"- {i}" for i in insights]
    (OUT / "documentation.md").write_text("\n".join(doc), encoding="utf-8")
    print("\n".join(doc)); print(f"\nDone. Open {OUT / 'dashboard.html'} in your browser.")

if __name__ == "__main__":
    main()
