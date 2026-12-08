
import json
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import kurtosis, skew
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")
st.set_page_config(page_title="PharmaForecast AI", page_icon="💊", layout="wide")

MODELS = ["Holt-Winters", "ARIMA", "SARIMA", "Prophet", "Theta",
          "Croston", "SBA", "TSB", "TBATS", "ADIDA", "iMAPA"]

# ---------- Data ----------
def read_csv(upload, label):
    if upload is None:
        return None
    try:
        upload.seek(0)
        df = pd.read_csv(upload, sep=None, engine="python", encoding="utf-8-sig")
        if df.shape[1] < 2:
            upload.seek(0)
            df = pd.read_csv(upload, sep=";", encoding="utf-8-sig")
        return df
    except Exception as e:
        st.error(f"Lecture impossible pour {label}: {e}")
        return None

def normalize_data(df, label):
    if df is None:
        return None
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    date_col = next((c for c in df.columns if c.lower() in
                     ["date", "dates", "semaine", "week", "ds"]), df.columns[0])
    dates = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    if dates.isna().any():
        bad = int(dates.isna().sum())
        raise ValueError(f"{label}: {bad} date(s) non reconnue(s) dans « {date_col} ».")
    df[date_col] = dates.dt.normalize()
    df = df.drop(columns=[c for c in df.columns if c != date_col and c.strip() == ""])
    for c in df.columns:
        if c != date_col:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
            if (df[c] < 0).any():
                raise ValueError(f"{label}: quantités négatives détectées dans {c}.")
    df = df.groupby(date_col, as_index=True).sum(numeric_only=True).sort_index()
    if df.index.has_duplicates:
        raise ValueError(f"{label}: dates dupliquées après agrégation.")
    df.index.name = "Date"
    return df

def align_weekly(df):
    # Conserve les dates observées et complète les semaines absentes à zéro.
    if df is None or df.empty:
        return df
    freq = pd.infer_freq(df.index)
    if freq is None:
        # Données hebdomadaires : ancrage au jour de la première observation.
        freq = "7D"
    idx = pd.date_range(df.index.min(), df.index.max(), freq=freq)
    return df.reindex(idx, fill_value=0)

def stats_series(y):
    x = pd.Series(y).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(x)
    mean = x.mean() if n else 0
    var = x.var(ddof=1) if n > 1 else 0
    sd = x.std(ddof=1) if n > 1 else 0
    cv = sd / mean if mean else np.nan
    positive = x[x > 0]
    adi = n / len(positive) if len(positive) else np.inf
    ac = x.autocorr(1) if n > 2 and x.nunique() > 1 else np.nan
    trend = np.nan
    if n > 1:
        trend = np.polyfit(np.arange(n), x.values, 1)[0]
    seasonal = np.nan
    if n >= 104 and x.nunique() > 1:
        try:
            dec = seasonal_decompose(x, model="additive", period=52, extrapolate_trend="freq")
            denom = np.nanvar(dec.resid + dec.seasonal)
            seasonal = max(0, 1 - np.nanvar(dec.resid) / denom) if denom else 0
        except Exception:
            pass
    return {
        "Observations": n, "Total": x.sum(), "Moyenne": mean, "Variance": var,
        "Écart-type": sd, "Médiane": x.median() if n else 0,
        "Minimum": x.min() if n else 0, "Maximum": x.max() if n else 0,
        "Zéros (%)": (x.eq(0).mean() * 100) if n else 0,
        "CV": cv, "CV²": cv**2 if pd.notna(cv) else np.nan,
        "ADI": adi, "Autocorrélation lag 1": ac, "Trend / semaine": trend,
        "Seasonal strength": seasonal,
        "Kurtosis": kurtosis(x, bias=False) if n > 3 else np.nan,
        "Skewness": skew(x, bias=False) if n > 2 else np.nan
    }

def metric_values(actual, pred, train):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    e = p - a
    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e**2))
    denom = np.sum(np.abs(a))
    wape = np.sum(np.abs(e)) / denom * 100 if denom else np.nan
    nonzero = a != 0
    mape = np.mean(np.abs(e[nonzero] / a[nonzero])) * 100 if nonzero.any() else np.nan
    mpe = np.mean(e[nonzero] / a[nonzero]) * 100 if nonzero.any() else np.nan
    scale = np.mean(np.abs(np.diff(np.asarray(train, dtype=float))))
    mase = mae / scale if scale > 0 else np.nan
    r2 = 1 - np.sum((a-p)**2) / np.sum((a-a.mean())**2) if np.sum((a-a.mean())**2) else np.nan
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "WAPE (%)": wape,
            "MASE": mase, "Bias": np.mean(e), "MPE (%)": mpe, "R²": r2}

# ---------- Forecasting algorithms ----------
def croston_forecast(y, h, alpha=.1, variant="croston"):
    y = np.asarray(y, dtype=float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z = y[nz[0]]
    p = nz[0] + 1
    q = 1
    last = nz[0]
    for i in nz[1:]:
        interval = i - last
        z = alpha * y[i] + (1-alpha) * z
        p = alpha * interval + (1-alpha) * p
        last = i
        q += 1
    rate = z / max(p, 1e-9)
    if variant == "sba":
        rate *= (1 - alpha/2)
    if variant == "tsb":
        # TSB updates demand probability every period, including zero periods.
        prob = len(nz) / len(y)
        size = np.mean(y[nz])
        for val in y:
            prob = alpha * (1.0 if val > 0 else 0.0) + (1-alpha) * prob
            if val > 0:
                size = alpha * val + (1-alpha) * size
        rate = prob * size
    return np.full(h, max(0, rate))

def forecast_one(name, y, h, params):
    y = pd.Series(y).astype(float).clip(lower=0)
    p = dict(params)
    aic = bic = np.nan
    if name == "Holt-Winters":
        model = ExponentialSmoothing(y, trend=p.get("trend", "add"),
             seasonal=p.get("seasonal", "add") if len(y) >= 104 else None,
             seasonal_periods=52 if len(y) >= 104 else None,
             damped_trend=p.get("damped_trend", False),
             initialization_method="estimated")
        fit = model.fit(optimized=True)
        out = fit.forecast(h).values
        aic, bic = getattr(fit, "aic", np.nan), getattr(fit, "bic", np.nan)
    elif name in ("ARIMA", "SARIMA"):
        order = tuple(p.get("order", [1,1,1]))
        seasonal_order = tuple(p.get("seasonal_order", [1,0,1,52])) if name == "SARIMA" else (0,0,0,0)
        if name == "SARIMA" and len(y) < 104:
            seasonal_order = (0,0,0,0)
        fit = ARIMA(y, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False).fit()
        out = fit.forecast(h).values
        aic, bic = fit.aic, fit.bic
    elif name == "Prophet":
        from prophet import Prophet
        frame = pd.DataFrame({"ds": y.index, "y": y.values})
        model = Prophet(yearly_seasonality=len(y) >= 104, weekly_seasonality=False,
                        daily_seasonality=False, changepoint_prior_scale=float(p.get("changepoint_prior_scale", .05)))
        model.fit(frame)
        future = pd.DataFrame({"ds": pd.date_range(y.index[-1] + pd.Timedelta(days=7), periods=h, freq="7D")})
        out = model.predict(future)["yhat"].values
    elif name == "Theta":
        fit = ThetaModel(y, period=52 if len(y) >= 104 else None).fit()
        out = fit.forecast(h).values
        aic, bic = getattr(fit, "aic", np.nan), getattr(fit, "bic", np.nan)
    elif name in ("Croston", "SBA", "TSB"):
        variant = {"Croston":"croston", "SBA":"sba", "TSB":"tsb"}[name]
        out = croston_forecast(y.values, h, float(p.get("alpha", .1)), variant)
    elif name == "TBATS":
        from tbats import TBATS
        estimator = TBATS(seasonal_periods=[52], use_trend=True, use_damped_trend=True)
        fit = estimator.fit(y.values)
        out = fit.forecast(steps=h)
    elif name in ("ADIDA", "iMAPA"):
        # Aggregation-based intermittent-demand baselines; average forecasts across scales.
        scales = [s for s in (2, 4, 8, 13) if len(y) // s >= 3]
        if not scales:
            scales = [1]
        forecasts = []
        for s in scales:
            agg = y.groupby(np.arange(len(y)) // s).sum()
            rate = agg.tail(max(3, min(13, len(agg)))).mean() / s
            forecasts.append(np.full(h, max(0, rate)))
        out = np.mean(forecasts, axis=0)
    else:
        raise ValueError("Modèle inconnu")
    return np.maximum(0, np.asarray(out, dtype=float)), aic, bic

def rolling_splits(n, horizon=8, min_train=52, max_folds=4):
    # Expanding window, validation windows chronologiques non chevauchantes si possible.
    starts = list(range(min_train, n-horizon+1, horizon))
    if not starts:
        starts = [max(12, n-horizon)]
    starts = starts[-max_folds:]
    return [(s, min(s+horizon, n)) for s in starts if s < n]

def evaluate_cv(name, y, params):
    vals = []
    for start, end in rolling_splits(len(y), horizon=8, min_train=min(52, max(12, len(y)//2))):
        train = y.iloc[:start]
        actual = y.iloc[start:end]
        try:
            pred, _, _ = forecast_one(name, train, len(actual), params)
            vals.append(metric_values(actual.values, pred, train.values)["WAPE (%)"])
        except Exception:
            continue
    return float(np.nanmean(vals)) if vals and np.isfinite(np.nanmean(vals)) else np.inf

def optimize_model(name, y, trials):
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective(trial):
            if name in ("Croston", "SBA", "TSB"):
                params = {"alpha": trial.suggest_float("alpha", .01, .5)}
            elif name == "Holt-Winters":
                params = {"trend": trial.suggest_categorical("trend", ["add", None]),
                          "seasonal": trial.suggest_categorical("seasonal", ["add", "mul"]),
                          "damped_trend": trial.suggest_categorical("damped_trend", [True, False])}
            elif name in ("ARIMA", "SARIMA"):
                order = [trial.suggest_int("p",0,2), trial.suggest_int("d",0,2), trial.suggest_int("q",0,2)]
                params = {"order": order}
                if name == "SARIMA":
                    params["seasonal_order"] = [trial.suggest_int("P",0,1), trial.suggest_int("D",0,1),
                                                trial.suggest_int("Q",0,1), 52]
            elif name == "Prophet":
                params = {"changepoint_prior_scale": trial.suggest_float("changepoint_prior_scale", .001, .5, log=True)}
            else:
                params = {}
            return evaluate_cv(name, y, params)
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=trials, show_progress_bar=False)
        return study.best_params, study.best_value
    except Exception as e:
        return {}, np.nan

# ---------- UI ----------
st.markdown("""
<style>
.main {background-color:#f7f9fc}
.block-container {padding-top:1.4rem; max-width:1500px}
[data-testid="stMetric"] {background:white;border:1px solid #e8edf4;padding:14px;border-radius:12px}
div[data-testid="stExpander"] {background:white;border-radius:10px}
</style>
""", unsafe_allow_html=True)

st.title("💊 PharmaForecast AI")
st.caption("Plateforme intelligente d'analyse et de prévision des ventes hebdomadaires de médicaments")

with st.sidebar:
    st.header("📂 Données")
    f_train = st.file_uploader("Ventes 2023–2025 (CSV)", type=["csv"], key="train")
    f_test = st.file_uploader("Ventes 2026 (CSV)", type=["csv"], key="test")
    st.caption("CSV séparé par « ; » ou « , », première colonne = date.")
    st.divider()
    st.header("⚙️ Exécution")
    horizon = st.number_input("Horizon de prévision (semaines)", 1, 104, 52)
    trials = st.slider("Essais Optuna par modèle", 5, 100, 20, 5)
    max_workers = st.slider("Exécutions parallèles", 1, 8, 3)
    st.caption("Sur Streamlit Cloud, privilégier 1 à 2 exécutions parallèles.")

if not f_train or not f_test:
    st.info("Importe les deux fichiers CSV dans le panneau latéral pour commencer.")
    st.markdown("**Format attendu :** `Date;Paracetamol;Amoxicilline;...`")
    st.stop()

try:
    train_df = align_weekly(normalize_data(read_csv(f_train, "2023-2025"), "2023-2025"))
    test_df = align_weekly(normalize_data(read_csv(f_test, "2026"), "2026"))
    common = [c for c in train_df.columns if c in test_df.columns]
    if not common:
        st.error("Aucun médicament commun entre les deux fichiers.")
        st.stop()
    if len(train_df) < 52:
        st.error("Il faut au minimum 52 observations hebdomadaires pour lancer l'analyse.")
        st.stop()
except Exception as e:
    st.error(str(e))
    st.stop()

totals = train_df[common].sum().sort_values(ascending=False)
choices = [f"{c}  |  {int(totals[c]):,} unités".replace(",", " ") for c in totals.index]
selected_label = st.selectbox("💊 Sélectionner un médicament (volume total 2023–2025)", choices)
drug = selected_label.split("  |  ")[0]
y = train_df[drug].astype(float)
actual_2026 = test_df[drug].astype(float)

st.divider()
st.subheader(f"Analyse historique — {drug}")
fig = go.Figure()
fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines+markers", name="Ventes historiques",
                         line=dict(color="#2563eb", width=2), marker=dict(size=4)))
fig.update_layout(height=360, template="plotly_white", hovermode="x unified",
                  xaxis_title="Date", yaxis_title="Quantité vendue", margin=dict(l=10,r=10,t=25,b=10))
st.plotly_chart(fig, use_container_width=True)

s = stats_series(y)
st.subheader("Indicateurs statistiques — historique")
cols = st.columns(4)
for i, (k, v) in enumerate(s.items()):
    if k in ("Observations", "Total", "Moyenne", "Zéros (%)", "CV", "CV²", "ADI", "Autocorrélation lag 1",
             "Trend / semaine", "Seasonal strength", "Écart-type", "Médiane"):
        val = f"{v:,.3f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("—" if not np.isfinite(v) else str(v))
        cols[i % 4].metric(k, val)

with st.expander("Voir tous les indicateurs statistiques"):
    st.dataframe(pd.DataFrame({"Indicateur": s.keys(), "Valeur": s.values()}), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Configuration des modèles")
st.caption("Les modèles sélectionnés sont exécutés dans la même session. Les dépendances Prophet et TBATS sont facultatives.")
selected_models = st.multiselect("Modèles à exécuter", MODELS, default=MODELS)
mode = st.radio("Méthode de paramétrage", ["Paramètres manuels", "Optimisation Optuna (Rolling-Origin)"], horizontal=True)

manual = {}
if mode == "Paramètres manuels":
    with st.expander("Paramètres avancés par modèle", expanded=True):
        for m in selected_models:
            with st.container(border=True):
                st.markdown(f"**{m}**")
                if m in ("Croston", "SBA", "TSB"):
                    manual[m] = {"alpha": st.slider(f"Alpha — {m}", .01, .5, .1, .01, key=f"a{m}")}
                elif m in ("ARIMA", "SARIMA"):
                    c1,c2,c3 = st.columns(3)
                    order = [c1.number_input(f"p — {m}",0,5,1,key=f"p{m}"),
                             c2.number_input(f"d — {m}",0,2,1,key=f"d{m}"),
                             c3.number_input(f"q — {m}",0,5,1,key=f"q{m}")]
                    manual[m] = {"order": order}
                    if m == "SARIMA":
                        c1,c2,c3,c4 = st.columns(4)
                        manual[m]["seasonal_order"] = [c1.number_input("P",0,2,1,key="sp"),
                            c2.number_input("D",0,1,0,key="sd"), c3.number_input("Q",0,2,1,key="sq"), 52]
                elif m == "Holt-Winters":
                    c1,c2 = st.columns(2)
                    manual[m] = {"trend": c1.selectbox("Tendance", ["add", None], key="hwt"),
                                 "seasonal": c2.selectbox("Saisonnalité", ["add","mul"], key="hws"),
                                 "damped_trend": st.checkbox("Tendance amortie", value=False, key="hwd")}
                elif m == "Prophet":
                    manual[m] = {"changepoint_prior_scale": st.number_input("Changepoint prior scale", .001, .5, .05, key="prop")}
                else:
                    manual[m] = {}

run = st.button("🚀 Lancer les prévisions", type="primary", use_container_width=True,
                disabled=(not selected_models))
if run:
    params_by_model = {}
    cv_scores = {}
    if mode.startswith("Optimisation"):
        st.info("Optimisation indépendante pour le médicament sélectionné et chaque modèle…")
        progress = st.progress(0)
        for i, m in enumerate(selected_models):
            with st.spinner(f"Optuna : {m}"):
                best, score = optimize_model(m, y, trials)
                params_by_model[m] = best
                cv_scores[m] = score
            progress.progress((i+1)/len(selected_models))
    else:
        params_by_model = manual

    results, forecasts, errors = {}, {}, {}
    progress = st.progress(0)
    status = st.empty()
    def run_model(m):
        pred, aic, bic = forecast_one(m, y, int(horizon), params_by_model.get(m, {}))
        return m, pred, aic, bic
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(run_model, m): m for m in selected_models}
        done = 0
        for future in as_completed(futures):
            m = futures[future]
            try:
                _, pred, aic, bic = future.result()
                forecasts[m] = pred
                results[m] = {"AIC": aic, "BIC": bic}
            except Exception as e:
                errors[m] = str(e)
            done += 1
            progress.progress(done/len(futures))
            status.write(f"Modèles terminés : {done}/{len(futures)}")
    st.session_state["forecast_results"] = {
        "drug": drug, "forecasts": forecasts, "params": params_by_model,
        "scores": cv_scores, "model_stats": results, "errors": errors,
        "horizon": int(horizon), "train": y, "actual": actual_2026
    }

if "forecast_results" in st.session_state and st.session_state["forecast_results"]["drug"] == drug:
    res = st.session_state["forecast_results"]
    forecasts = res["forecasts"]
    if res["errors"]:
        with st.expander("Erreurs / modèles indisponibles", expanded=True):
            for m,e in res["errors"].items():
                st.warning(f"{m} : {e}")
    if forecasts:
        st.divider()
        st.subheader("Prévisions — horizon demandé")
        future_dates = pd.date_range(y.index[-1] + pd.Timedelta(days=7), periods=res["horizon"], freq="7D")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y.index, y=y.values, name="Historique", line=dict(color="#64748b")))
        for m,pred in forecasts.items():
            fig.add_trace(go.Scatter(x=future_dates, y=pred, name=m, mode="lines"))
        fig.update_layout(template="plotly_white", height=440, hovermode="x unified",
                          xaxis_title="Date", yaxis_title="Quantité prévue", margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Indicateurs des prévisions")
        stat_rows = []
        for m,pred in forecasts.items():
            row = {"Modèle":m, **stats_series(pred)}
            stat_rows.append(row)
        st.dataframe(pd.DataFrame(stat_rows).set_index("Modèle").T, use_container_width=True)

        st.divider()
        st.subheader("Comparaison avec les ventes réelles 2026")
        compare = pd.DataFrame(index=future_dates)
        compare.index.name = "Date"
        for m,pred in forecasts.items():
            compare[m] = pred
        actual_aligned = actual_2026.reindex(future_dates)
        compare.insert(0, "Réel 2026", actual_aligned)
        st.caption("Les semaines sans observation réelle restent vides : elles ne sont pas assimilées à des ventes nulles.")
        st.dataframe(compare, use_container_width=True)

        metric_rows = []
        for m,pred in forecasts.items():
            actual_mask = actual_aligned.notna()
            row = {"Modèle":m}
            if actual_mask.any():
                row.update(metric_values(actual_aligned[actual_mask].values,
                                         pred[actual_mask.values], y.values))
            else:
                row.update({k:np.nan for k in ["MAE","RMSE","MAPE (%)","WAPE (%)","MASE","Bias","MPE (%)","R²"]})
            row.update(res["model_stats"].get(m, {}))
            row["Score CV WAPE (%)"] = res["scores"].get(m, np.nan)
            metric_rows.append(row)
        metrics = pd.DataFrame(metric_rows)
        st.subheader("Performance des modèles")
        sort_col = st.selectbox("Trier le classement selon", [c for c in metrics.columns if c != "Modèle"], index=3)
        ascending = st.radio("Ordre", ["Croissant", "Décroissant"], horizontal=True) == "Croissant"
        st.dataframe(metrics.sort_values(sort_col, ascending=ascending, na_position="last")
                     .style.format(precision=3), use_container_width=True, hide_index=True)

        st.subheader("Paramètres retenus")
        st.json(res["params"])
        c1,c2 = st.columns(2)
        with c1:
            st.download_button("⬇️ Télécharger les prévisions CSV",
                compare.to_csv(index_label="Date", sep=";", decimal=",").encode("utf-8-sig"),
                file_name=f"previsions_{drug.replace(' ','_')}.csv", mime="text/csv", use_container_width=True)
        with c2:
            st.download_button("⬇️ Télécharger les métriques CSV",
                metrics.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                file_name=f"performances_{drug.replace(' ','_')}.csv", mime="text/csv", use_container_width=True)
