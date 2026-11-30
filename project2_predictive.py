"""Project 2: Medailockr Predictive Analytics - Appointment No-Show Prediction
Supports the 'Instant Appointments' feature: predict which booked appointments will be missed so
reminders / rebooking can be targeted.
Pipeline: EDA -> feature engineering -> model training -> evaluation -> visualization -> final report.
Usage: python project2_predictive.py [optional_data.csv with a 'no_show' column (0/1)]
NOTE: the default data is SYNTHETIC (illustrative), not real patient data.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

OUT = Path("output_predictive"); OUT.mkdir(exist_ok=True)
SEED = 42
LEAD_BINS, LEAD_LABELS = [-1, 0, 3, 7, 14, 365], ["Same day", "1-3 days", "4-7 days", "8-14 days", "15+ days"]

def generate_data(n=6000):
    rng = np.random.default_rng(SEED)
    mode = rng.choice(["In-clinic", "Tele-visit"], n, p=[.6, .4])
    visits = rng.poisson(3, n)
    df = pd.DataFrame({
        "appointment_id": np.arange(1, n + 1),
        "age": rng.integers(18, 80, n),
        "gender": rng.choice(["Female", "Male"], n),
        "lead_time_days": rng.exponential(6, n).astype(int).clip(0, 60),
        "specialty": rng.choice(["General", "Dermatology", "Cardiology", "Pediatrics", "Orthopedics"], n),
        "mode": mode,
        "distance_km": np.where(mode == "In-clinic", rng.gamma(2, 4, n), 0).round(1),
        "previous_visits": visits,
        "previous_no_shows": rng.binomial(visits, .18),
        "reminder_sent": rng.choice([0, 1], n, p=[.4, .6]),
        "has_insurance": rng.choice([0, 1], n),
        "day_of_week": rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], n),
        "consultation_fee": rng.normal(600, 250, n).clip(150, 2000).round(0),
    })
    z = (-1.0 + 0.09 * df.lead_time_days + 0.8 * df.previous_no_shows - 1.1 * df.reminder_sent + 0.06 * df.distance_km
         - 0.4 * (df["mode"] == "Tele-visit") - 0.35 * df.has_insurance + 0.25 * df.day_of_week.isin(["Sat", "Sun"])
         + 0.0004 * (df.consultation_fee - 600) + rng.normal(0, .4, n))
    df["no_show"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    for c in ["consultation_fee", "distance_km"]:
        df.loc[rng.choice(n, 60, replace=False), c] = np.nan
    return df

def engineer(df):
    df = df.copy()
    for c in df.select_dtypes("number").columns.drop(["no_show", "appointment_id"], errors="ignore"):
        df[c] = df[c].fillna(df[c].median())
    df["history_no_show_rate"] = df.previous_no_shows / (df.previous_visits + 1)
    df["is_weekend"] = df.day_of_week.isin(["Sat", "Sun"]).astype(int)
    df["is_new_patient"] = (df.previous_visits == 0).astype(int)
    df["long_distance"] = (df.distance_km > 10).astype(int)
    df["lead_time_group"] = pd.cut(df.lead_time_days, LEAD_BINS, labels=LEAD_LABELS)
    X = pd.get_dummies(df.drop(columns=["appointment_id", "no_show"]), drop_first=True).astype(float)
    return X, df["no_show"]

def eda(df):
    d = df.copy(); d["lead_time_group"] = pd.cut(d.lead_time_days, LEAD_BINS, labels=LEAD_LABELS)
    lab = d.no_show.map({0: "Attended", 1: "No-show"}); figs = {}
    figs["No-show distribution"] = px.pie(d, names=lab, hole=.5, color_discrete_sequence=["#60a5fa", "#ef4444"])
    r = d.groupby("lead_time_group", observed=True).no_show.mean().reset_index()
    figs["No-show rate by lead time"] = px.bar(r, x="lead_time_group", y="no_show", color_discrete_sequence=["#6366f1"])
    r = d.groupby("reminder_sent").no_show.mean().reset_index(); r["reminder_sent"] = r.reminder_sent.map({0: "No reminder", 1: "Reminder sent"})
    figs["No-show rate by reminder"] = px.bar(r, x="reminder_sent", y="no_show", color_discrete_sequence=["#f59e0b"])
    figs["Previous no-shows vs no-show rate"] = px.bar(d.groupby("previous_no_shows").no_show.mean().reset_index(),
                                                       x="previous_no_shows", y="no_show", color_discrete_sequence=["#10b981"])
    corr = d.select_dtypes("number").drop(columns="appointment_id").corr()
    figs["Correlation heatmap"] = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    return figs

def main():
    df = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else generate_data()
    df.to_csv(OUT / "appointment_data.csv", index=False)
    X, y = engineer(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=SEED)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, probs = [], {}
    for name, mdl in models.items():
        cv_auc = cross_val_score(mdl, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
        mdl.fit(Xtr, ytr); p = mdl.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int); probs[name] = p
        rows.append({"Model": name, "CV AUC": cv_auc, "Accuracy": accuracy_score(yte, pred),
                     "Precision": precision_score(yte, pred), "Recall": recall_score(yte, pred),
                     "F1": f1_score(yte, pred), "Test AUC": roc_auc_score(yte, p)})
    res = pd.DataFrame(rows).set_index("Model").round(3)
    best = res["Test AUC"].idxmax(); bm = models[best]
    print(res, f"\nBest model: {best}")

    figs = eda(df)
    roc = go.Figure()
    for n, p in probs.items():
        f, t, _ = roc_curve(yte, p); roc.add_scatter(x=f, y=t, name=f"{n} (AUC {roc_auc_score(yte, p):.3f})")
    roc.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Random")
    roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    figs["ROC curves"] = roc
    cm = confusion_matrix(yte, (probs[best] >= .5).astype(int))
    figs[f"Confusion matrix ({best})"] = px.imshow(cm, text_auto=True, x=["Pred: Attend", "Pred: No-show"],
                                                    y=["Actual: Attend", "Actual: No-show"], color_continuous_scale="Blues")
    est = bm[-1] if hasattr(bm, "steps") else bm
    imp = (np.abs(est.coef_[0]) if hasattr(est, "coef_") else est.feature_importances_)
    imp = pd.Series(imp, X.columns).nlargest(12).sort_values()
    figs["Top drivers of no-shows"] = px.bar(x=imp.values, y=imp.index, orientation="h", color_discrete_sequence=["#10b981"])
    for f in figs.values(): f.update_layout(template="plotly_white", height=420, margin=dict(t=30, b=30))

    top3 = ", ".join(imp.index[::-1][:3])
    rem = df.groupby("reminder_sent").no_show.mean()
    risk = pd.Series(probs[best], index=yte.index)
    at_risk = df.loc[risk.nlargest(10).index, ["appointment_id", "specialty", "mode", "lead_time_days", "previous_no_shows", "reminder_sent"]]
    at_risk.insert(1, "no_show_probability", risk.nlargest(10).round(3).values)
    at_risk.to_csv(OUT / "top_at_risk_appointments.csv", index=False)
    sections = "".join(f"<div class='box'><h3>{t}</h3>{f.to_html(full_html=False, include_plotlyjs=(i == 0))}</div>"
                       for i, (t, f) in enumerate(figs.items()))
    html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Medailockr Predictive Analytics Report</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f1f5f9;margin:0;padding:24px;color:#0f172a;max-width:1100px;margin:auto}}
.box{{background:#fff;border-radius:12px;padding:18px;box-shadow:0 1px 4px #0001;margin-bottom:20px}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:8px 12px;border-bottom:1px solid #e2e8f0;text-align:right}}th:first-child,td:first-child{{text-align:left}}</style></head><body>
<h1>Medailockr: Appointment No-Show Prediction</h1>
<div class='box'><h3>Summary</h3><ul><li>Dataset: {len(df):,} appointments (illustrative), no-show rate {y.mean():.1%}.</li>
<li>Best model: <b>{best}</b> (test ROC-AUC {res.loc[best, 'Test AUC']:.3f}, recall {res.loc[best, 'Recall']:.3f}, F1 {res.loc[best, 'F1']:.3f}).</li>
<li>Top drivers: {top3}.</li>
<li>Reminders matter: no-show rate is {rem.get(1, float('nan')):.1%} with a reminder vs {rem.get(0, float('nan')):.1%} without.</li>
<li>Recommendation: send reminders for every booking, and confirm or rebook long-lead and repeat no-show appointments.</li></ul></div>
<div class='box'><h3>Model Comparison</h3>{res.reset_index().to_html(index=False, border=0)}</div>{sections}
<div class='box'><h3>Top 10 At-Risk Appointments (test set)</h3>{at_risk.to_html(index=False, border=0)}</div></body></html>"""
    (OUT / "final_report.html").write_text(html, encoding="utf-8")
    res.to_csv(OUT / "model_comparison.csv")
    print(f"\nDone. Open {OUT / 'final_report.html'} in your browser.")

if __name__ == "__main__":
    main()
