
# Pharmacy Forecasting Lab
# Run: streamlit run app.py

import warnings
warnings.filterwarnings("ignore")

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from scipy.stats import skew, kurtosis
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.seasonal import STL

try:
    from prophet import Prophet
except ImportError:
    Prophet = None

try:
    from tbats import TBATS
except ImportError:
    TBATS = None

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Pharmacy Forecasting Lab",
    page_icon="💊",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    max-width: 1600px;
}
.hero {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(110deg,#102a43,#176b87,#38a3a5);
    color: white;
    margin-bottom: 25px;
}
.hero h1 {font-size: 2.2rem;}
[data-testid="stMetric"] {
    background: rgba(128,128,128,.06);
    border: 1px solid rgba(128,128,128,.18);
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>💊 Pharmacy Forecasting Lab</h1>
<p>Weekly demand forecasting · Intermittent demand · Statistical modeling · 2026 evaluation</p>
</div>
""", unsafe_allow_html=True)

HORIZON = 52
SEASONAL_PERIOD = 52

MODELS = [
    "Holt-Winters", "ARIMA", "SARIMA", "Prophet",
    "Theta", "Croston", "SBA", "TSB",
    "TBATS", "ADIDA", "iMAPA"
]


# ============================================================
# 2. DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv(content):

    df = pd.read_csv(
        BytesIO(content),
        sep=";",
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip()

    if "date" not in df.columns:
        raise ValueError("La colonne date est introuvable.")

    df["date"] = pd.to_datetime(
        df["date"],
        dayfirst=True,
        errors="coerce"
    )

    df = df.dropna(subset=["date"])
    df = df.sort_values("date")

    for col in df.columns:

        if col == "date":
            continue

        df[col] = pd.to_numeric(
            df[col].astype(str)
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False),
            errors="coerce"
        ).fillna(0)

        df[col] = df[col].clip(lower=0)

    return df.groupby("date").sum(numeric_only=True).sort_index()


@st.cache_data(show_spinner=False)
def prepare_data(hist_bytes, test_bytes):

    hist = load_csv(hist_bytes)
    test = load_csv(test_bytes)

    products = [
        c for c in hist.columns
        if c in test.columns
    ]

    if not products:
        raise ValueError(
            "Aucun médicament commun entre les deux fichiers."
        )

    # Infer weekly anchor from historical data.
    weekday = int(hist.index.dayofweek.mode()[0]) # type: ignore

    aliases = [
        "W-MON", "W-TUE", "W-WED", "W-THU",
        "W-FRI", "W-SAT", "W-SUN"
    ]

    freq = aliases[weekday]

    histories = {}
    tests = {}

    for product in products:

        h = hist[product].copy()
        t = test[product].copy()

        h = h[~h.index.duplicated(keep="last")]
        t = t[~t.index.duplicated(keep="last")]

        h = h.sort_index()
        t = t.sort_index()

        h_index = pd.date_range(
            h.index.min(), h.index.max(), freq=freq
        )

        t_index = pd.date_range(
            t.index.min(), t.index.max(), freq=freq
        )

        histories[product] = h.reindex(
            h_index
        ).fillna(0).astype(float)

        tests[product] = t.reindex(
            t_index
        ).fillna(0).astype(float)

    return histories, tests, freq


# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

def diagnostics(y):

    x = np.asarray(y, dtype=float)

    mean = np.mean(x)
    std = np.std(x, ddof=1) if len(x) > 1 else 0

    variance = np.var(x, ddof=1) if len(x) > 1 else 0

    cv = std / mean if mean > 0 else np.nan

    cv2 = cv ** 2 if np.isfinite(cv) else np.nan

    positive = x[x > 0]

    adi = (
        len(x) / len(positive)
        if len(positive) else np.inf
    )

    if not np.isfinite(adi) or not np.isfinite(cv2):
        pattern = "No demand"
    elif adi <= 1.32 and cv2 <= 0.49:
        pattern = "Smooth"
    elif adi > 1.32 and cv2 <= 0.49:
        pattern = "Intermittent"
    elif adi <= 1.32 and cv2 > 0.49:
        pattern = "Erratic"
    else:
        pattern = "Lumpy"

    acf1 = pd.Series(x).autocorr(1)
    acf52 = pd.Series(x).autocorr(52)

    trend_strength = np.nan
    seasonal_strength = np.nan

    if len(x) >= 156:

        try:

            decomposition = STL(
                x,
                period=52,
                robust=True
            ).fit()

            resid = np.var(decomposition.resid)

            trend_denominator = np.var(
                decomposition.resid + decomposition.trend
            )

            seasonal_denominator = np.var(
                decomposition.resid + decomposition.seasonal
            )

            if trend_denominator > 0:
                trend_strength = max(
                    0, 1 - resid / trend_denominator
                )

            if seasonal_denominator > 0:
                seasonal_strength = max(
                    0, 1 - resid / seasonal_denominator
                )

        except Exception:
            pass

    return {
        "Mean": mean,
        "Variance": variance,
        "Std": std,
        "Median": np.median(x),
        "Minimum": np.min(x),
        "Maximum": np.max(x),
        "Skewness": skew(x) if len(x) > 2 else np.nan,
        "Kurtosis": kurtosis(x) if len(x) > 3 else np.nan,
        "Zero weeks (%)": np.mean(x == 0) * 100,
        "CV": cv,
        "CV²": cv2,
        "ADI": adi,
        "ACF lag 1": acf1,
        "ACF lag 52": acf52,
        "Trend strength": trend_strength,
        "Seasonal strength": seasonal_strength,
        "Demand pattern": pattern
    }


# ============================================================
# 4. INTERMITTENT DEMAND MODELS
# ============================================================

def croston(y, horizon, alpha=0.1, method="croston", beta=0.1):

    x = np.asarray(y, dtype=float)

    nonzero = np.where(x > 0)[0]

    if len(nonzero) == 0:
        return np.zeros(horizon)

    if method == "tsb":

        p = np.mean(x > 0)
        z = x[nonzero[0]]

        for value in x:

            p += beta * ((value > 0) - p)

            if value > 0:
                z += alpha * (value - z)

        rate = p * z

    else:

        first = nonzero[0]

        z = x[first]
        interval = first + 1
        last = first

        for idx in nonzero[1:]:

            gap = idx - last

            z += alpha * (x[idx] - z)

            interval += alpha * (gap - interval)

            last = idx

        rate = z / max(interval, 1e-8)

        if method == "sba":
            rate *= 1 - alpha / 2

    return np.maximum(0, np.full(horizon, rate))


def aggregate_series(y, k):

    x = np.asarray(y)

    n = int(np.ceil(len(x) / k))

    x = np.pad(
        x,
        (0, n * k - len(x))
    )

    return x.reshape(n, k).sum(axis=1)


def adida(y, horizon, k=4):

    aggregated = aggregate_series(y, k)

    rate = np.mean(aggregated[-min(8, len(aggregated)):]) / k

    return np.full(horizon, max(0, rate))


def imapa(y, horizon, max_k=8):

    forecasts = [
        adida(y, horizon, k)
        for k in range(1, max_k + 1)
    ]

    return np.mean(forecasts, axis=0)


# ============================================================
# 5. MODEL PARAMETERS
# ============================================================

def default_params(model):

    params = {

        "Holt-Winters": {
            "trend": "add",
            "seasonal": "add",
            "damped_trend": True
        },

        "ARIMA": {
            "order": (1, 1, 1)
        },

        "SARIMA": {
            "order": (1, 1, 1),
            "seasonal_order": (1, 0, 1, 52)
        },

        "Prophet": {
            "changepoint_prior_scale": 0.05,
            "seasonality_mode": "additive"
        },

        "Theta": {},

        "Croston": {"alpha": 0.1},

        "SBA": {"alpha": 0.1},

        "TSB": {"alpha": 0.1, "beta": 0.1},

        "TBATS": {
            "use_arma_errors": False,
            "use_box_cox": False
        },

        "ADIDA": {"aggregation": 4},

        "iMAPA": {"max_aggregation": 8}
    }

    return params[model].copy()


# ============================================================
# 6. FORECASTING ENGINE
# ============================================================

def fit_predict(model, y, horizon, params):

    x = np.asarray(y, dtype=float)

    if len(x) < 8:
        raise ValueError("Historique insuffisant.")

    if np.all(x == 0):
        return np.zeros(horizon)

    if model == "Holt-Winters":

        seasonal = (
            params["seasonal"]
            if len(x) >= 104 else None
        )

        fit = ExponentialSmoothing(
            x,
            trend=params["trend"],
            seasonal=seasonal,
            seasonal_periods=52 if seasonal else None,
            damped_trend=params["damped_trend"],
            initialization_method="estimated"
        ).fit(optimized=True)

        pred = fit.forecast(horizon)

    elif model in ["ARIMA", "SARIMA"]:

        seasonal_order = (
            params.get("seasonal_order", (0, 0, 0, 0))
            if model == "SARIMA"
            else (0, 0, 0, 0)
        )

        fit = ARIMA(
            x,
            order=params["order"],
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit()

        pred = fit.forecast(horizon)

    elif model == "Prophet":

        if Prophet is None:
            raise ImportError("Prophet non installé.")

        dates = pd.date_range(
            start="2023-01-01",
            periods=len(x),
            freq="W"
        )

        df = pd.DataFrame({
            "ds": dates,
            "y": x
        })

        estimator = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=params[
                "changepoint_prior_scale"
            ],
            seasonality_mode=params["seasonality_mode"]
        )

        estimator.fit(df)

        future = estimator.make_future_dataframe(
            periods=horizon,
            freq="W"
        )

        pred = estimator.predict(
            future
        )["yhat"].tail(horizon).values

    elif model == "Theta":

        period = 52 if len(x) >= 104 else 1

        fit = ThetaModel(
            x,
            period=period,
            deseasonalize=period > 1
        ).fit()

        pred = fit.forecast(horizon)

    elif model == "Croston":

        pred = croston(
            x, horizon,
            params["alpha"], "croston"
        )

    elif model == "SBA":

        pred = croston(
            x, horizon,
            params["alpha"], "sba"
        )

    elif model == "TSB":

        pred = croston(
            x, horizon,
            params["alpha"], "tsb",
            params["beta"]
        )

    elif model == "TBATS":

        if TBATS is None:
            raise ImportError("TBATS non installé.")

        estimator = TBATS(
            seasonal_periods=[52],
            use_arma_errors=params["use_arma_errors"],
            use_box_cox=params["use_box_cox"],
            n_jobs=1
        )

        fit = estimator.fit(x)

        pred = fit.forecast(steps=horizon) # type: ignore

    elif model == "ADIDA":

        pred = adida(
            x, horizon,
            params["aggregation"]
        )

    elif model == "iMAPA":

        pred = imapa(
            x, horizon,
            params["max_aggregation"]
        )

    else:

        raise ValueError("Modèle inconnu.")

    pred = np.asarray(pred, dtype=float)

    return np.maximum(
        0,
        np.nan_to_num(
            pred,
            nan=0,
            posinf=0,
            neginf=0
        )
    )


# ============================================================
# 7. METRICS
# ============================================================

def metrics(actual, predicted):

    a = np.asarray(actual)
    p = np.asarray(predicted)

    n = min(len(a), len(p))

    a, p = a[:n], p[:n]

    error = p - a

    denominator = np.abs(a) + np.abs(p)

    nonzero = a != 0

    return {

        "MAE": np.mean(np.abs(error)),

        "RMSE": np.sqrt(np.mean(error ** 2)),

        "MAPE": (
            np.mean(np.abs(error[nonzero] / a[nonzero])) * 100
            if np.any(nonzero) else np.nan
        ),

        "sMAPE": np.mean(
            2 * np.abs(error) /
            np.where(denominator == 0, 1, denominator)
        ) * 100,

        "WAPE": (
            np.sum(np.abs(error)) / np.sum(np.abs(a)) * 100
            if np.sum(np.abs(a)) > 0 else np.nan
        ),

        "Bias": np.mean(error)
    }


# ============================================================
# 8. ROLLING-ORIGIN VALIDATION
# ============================================================

def rolling_splits(y, folds=3, horizon=13):

    n = len(y)

    h = min(horizon, max(1, (n - 52) // folds))

    splits = []

    for i in range(folds, 0, -1):

        origin = n - i * h

        if origin >= 52 and origin + h <= n:

            splits.append((
                y.iloc[:origin],
                y.iloc[origin:origin+h]
            ))

    return splits


def suggest_params(trial, model):

    if model == "Holt-Winters":

        return {
            "trend": trial.suggest_categorical(
                "trend", ["add", None]
            ),
            "seasonal": trial.suggest_categorical(
                "seasonal", ["add", "mul"]
            ),
            "damped_trend": trial.suggest_categorical(
                "damped_trend", [True, False]
            )
        }

    if model in ["ARIMA", "SARIMA"]:

        p = trial.suggest_int("p", 0, 2)
        d = trial.suggest_int("d", 0, 2)
        q = trial.suggest_int("q", 0, 2)

        params = {"order": (p, d, q)}

        if model == "SARIMA":

            P = trial.suggest_int("P", 0, 1)
            D = trial.suggest_int("D", 0, 1)
            Q = trial.suggest_int("Q", 0, 1)

            params["seasonal_order"] = (P, D, Q, 52) # type: ignore

        return params

    if model == "Prophet":

        return {
            "changepoint_prior_scale":
                trial.suggest_float(
                    "changepoint_prior_scale",
                    0.001, 0.5, log=True
                ),
            "seasonality_mode":
                trial.suggest_categorical(
                    "seasonality_mode",
                    ["additive", "multiplicative"]
                )
        }

    if model in ["Croston", "SBA", "TSB"]:

        params = {
            "alpha": trial.suggest_float(
                "alpha", 0.01, 0.5
            )
        }

        if model == "TSB":

            params["beta"] = trial.suggest_float(
                "beta", 0.01, 0.5
            )

        return params

    if model == "ADIDA":

        return {
            "aggregation": trial.suggest_int(
                "aggregation", 2, 13
            )
        }

    if model == "iMAPA":

        return {
            "max_aggregation": trial.suggest_int(
                "max_aggregation", 2, 13
            )
        }

    if model == "TBATS":

        return {
            "use_arma_errors":
                trial.suggest_categorical(
                    "use_arma_errors", [True, False]
                ),
            "use_box_cox":
                trial.suggest_categorical(
                    "use_box_cox", [True, False]
                )
        }

    return {}


def optimize_model(model, y, trials):

    if optuna is None:
        raise ImportError("Optuna non installé.")

    splits = rolling_splits(y)

    if not splits:
        raise ValueError("Historique insuffisant.")

    def objective(trial):

        params = suggest_params(trial, model)

        scores = []

        for train, valid in splits:

            pred = fit_predict(
                model,
                train,
                len(valid),
                params
            )

            score = metrics(
                valid.values,
                pred
            )["RMSE"]

            scores.append(score)

        return np.mean(scores)

    study = optuna.create_study(
        direction="minimize"
    )

    study.optimize(
        objective,
        n_trials=trials,
        show_progress_bar=False,
        catch=(Exception,)
    )

    valid_trials = [
        t for t in study.trials
        if t.value is not None
    ]

    if not valid_trials:
        raise ValueError("Aucun trial valide.")

    raw = study.best_params

    if model in ["ARIMA", "SARIMA"]:

        params = {
            "order": (
                raw["p"], raw["d"], raw["q"]
            )
        }

        if model == "SARIMA":

            params["seasonal_order"] = ( # type: ignore
                raw["P"], raw["D"], raw["Q"], 52
            )

    else:

        params = raw.copy()

    return params, study.best_value


# ============================================================
# 9. PARALLEL FORECASTING
# ============================================================

def execute_models(y, selected, params):

    results = {}
    errors = {}

    def worker(model):

        try:

            prediction = fit_predict(
                model,
                y,
                HORIZON,
                params[model]
            )

            return model, prediction, None

        except Exception as exc:

            return model, None, str(exc)

    progress = st.progress(0)

    status = st.empty()

    with ThreadPoolExecutor(
        max_workers=min(4, len(selected))
    ) as executor:

        futures = [
            executor.submit(worker, model)
            for model in selected
        ]

        for i, future in enumerate(as_completed(futures), 1):

            model, prediction, error = future.result()

            if error:

                errors[model] = error

            else:

                results[model] = prediction

            progress.progress(i / len(selected))

            status.caption(
                f"Modèles terminés : {i}/{len(selected)}"
            )

    progress.empty()
    status.empty()

    return results, errors


# ============================================================
# 10. SESSION STATE
# ============================================================

for key, value in {
    "forecasts": {},
    "best_params": {},
    "optimization": {},
    "errors": {}
}.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 11. FILE UPLOAD
# ============================================================

with st.expander("📂 Importation des données", expanded=True):

    c1, c2 = st.columns(2)

    with c1:

        hist_file = st.file_uploader(
            "Ventes2023-2025.csv",
            type="csv"
        )

    with c2:

        test_file = st.file_uploader(
            "Ventes2026.csv",
            type="csv"
        )

if not hist_file or not test_file:

    st.info("Charge les deux fichiers CSV pour commencer.")

    st.stop()

try:

    histories, tests, weekly_freq = prepare_data(
        hist_file.getvalue(),
        test_file.getvalue()
    )

except Exception as exc:

    st.error(f"Erreur de chargement : {exc}")

    st.stop()


# ============================================================
# 12. MEDICINE SELECTION
# ============================================================

products = list(histories.keys())

totals = {
    p: histories[p].sum()
    for p in products
}

products.sort(
    key=lambda p: totals[p],
    reverse=True
)

labels = {
    p: f"{p} (Ventes 23/25 : {totals[p]:,.0f} unités)"
    for p in products
}

selected_label = st.selectbox(
    "💊 Choisir un médicament",
    [labels[p] for p in products]
)

product = next(
    p for p in products
    if labels[p] == selected_label
)

y = histories[product]

actual = tests[product]


# ============================================================
# 13. MAIN TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "📊 Analyse exploratoire",
    "🧪 Modèles & optimisation",
    "🎯 Prévisions 2026"
])


# ============================================================
# TAB 1: EDA
# ============================================================

with tab1:

    st.subheader(f"Historique : {product}")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y.index,
            y=y.values,
            name="Ventes",
            mode="lines",
            fill="tozeroy"
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=420,
        hovermode="x unified",
        xaxis_title="Date",
        yaxis_title="Quantité"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    d = diagnostics(y)

    st.markdown("### Statistiques descriptives")

    keys = [
        "Mean", "Variance", "Std",
        "Median", "Minimum", "Maximum",
        "Skewness", "Kurtosis",
        "Zero weeks (%)", "CV", "CV²", "ADI",
        "ACF lag 1", "ACF lag 52",
        "Trend strength", "Seasonal strength"
    ]

    for start in range(0, len(keys), 4):

        cols = st.columns(4)

        for col, key in zip(
            cols,
            keys[start:start+4]
        ):

            val = d[key]

            if key == "Zero weeks (%)":
                display = f"{val:.2f}%"

            elif np.isfinite(val):
                display = f"{val:,.3f}"

            else:
                display = "N/A"

            col.metric(key, display)

    st.markdown("### Typologie Syntetos–Boylan")

    st.metric(
        "Classification",
        d["Demand pattern"]
    )

    st.caption(
        "Classification basée sur ADI = 1,32 et CV² = 0,49."
    )

    with st.expander("Tableau statistique complet"):

        st.dataframe(
            pd.DataFrame(
                list(d.items()),
                columns=["Indicateur", "Valeur"]
            ),
            use_container_width=True
        )


# ============================================================
# TAB 2: MODEL LAB
# ============================================================

with tab2:

    st.subheader("Laboratoire des modèles")

    selected_models = st.multiselect(
        "Modèles à exécuter",
        MODELS,
        default=MODELS
    )

    mode = st.radio(
        "Mode",
        ["Manuel", "Optimisation automatique"],
        horizontal=True
    )

    manual_params = {}

    if mode == "Manuel":

        st.markdown("### Paramètres des modèles")

        for model in selected_models:

            params = default_params(model)

            with st.expander(model):

                if model == "Holt-Winters":

                    params["trend"] = st.selectbox(
                        "Trend",
                        ["add", None],
                        key="hw_trend"
                    )

                    params["seasonal"] = st.selectbox(
                        "Seasonal",
                        ["add", "mul"],
                        key="hw_seasonal"
                    )

                    params["damped_trend"] = st.checkbox(
                        "Damped trend",
                        True,
                        key="hw_damped"
                    )

                elif model in ["ARIMA", "SARIMA"]:

                    c1, c2, c3 = st.columns(3)

                    p = c1.number_input(
                        "p", 0, 4, 1,
                        key=f"{model}_p"
                    )

                    d = c2.number_input(
                        "d", 0, 2, 1,
                        key=f"{model}_d"
                    )

                    q = c3.number_input(
                        "q", 0, 4, 1,
                        key=f"{model}_q"
                    )

                    params["order"] = (
                        int(p), int(d), int(q)
                    )

                    if model == "SARIMA":

                        c1, c2, c3 = st.columns(3)

                        P = c1.number_input(
                            "P", 0, 2, 1,
                            key="sar_P"
                        )

                        D = c2.number_input(
                            "D", 0, 1, 0,
                            key="sar_D"
                        )

                        Q = c3.number_input(
                            "Q", 0, 2, 1,
                            key="sar_Q"
                        )

                        params["seasonal_order"] = (
                            int(P), int(D), int(Q), 52
                        )

                elif model == "Prophet":

                    params["seasonality_mode"] = st.selectbox(
                        "Seasonality",
                        ["additive", "multiplicative"],
                        key="prophet_mode"
                    )

                    params["changepoint_prior_scale"] = st.slider(
                        "Changepoint prior",
                        0.001, 0.5, 0.05,
                        key="prophet_cps"
                    )

                elif model in ["Croston", "SBA", "TSB"]:

                    params["alpha"] = st.slider(
                        "Alpha",
                        0.01, 0.5, 0.1,
                        key=f"{model}_alpha"
                    )

                    if model == "TSB":

                        params["beta"] = st.slider(
                            "Beta",
                            0.01, 0.5, 0.1,
                            key="tsb_beta"
                        )

                elif model == "ADIDA":

                    params["aggregation"] = st.slider(
                        "Aggregation period",
                        2, 13, 4,
                        key="adida_k"
                    )

                elif model == "iMAPA":

                    params["max_aggregation"] = st.slider(
                        "Maximum aggregation",
                        2, 13, 8,
                        key="imapa_k"
                    )

                elif model == "TBATS":

                    params["use_arma_errors"] = st.checkbox(
                        "ARMA errors",
                        False,
                        key="tbats_arma"
                    )

                    params["use_box_cox"] = st.checkbox(
                        "Box-Cox",
                        False,
                        key="tbats_box"
                    )

            manual_params[model] = params

        if st.button(
            "🚀 Lancer les prévisions (52 semaines)",
            type="primary",
            disabled=not selected_models
        ):

            results, errors = execute_models(
                y,
                selected_models,
                manual_params
            )

            st.session_state.forecasts[product] = results
            st.session_state.errors[product] = errors
            st.session_state.best_params[product] = manual_params

            st.success(
                f"{len(results)} modèles exécutés."
            )

            if errors:

                st.warning("Certains modèles ont échoué.")

                st.dataframe(
                    pd.DataFrame(
                        list(errors.items()),
                        columns=["Modèle", "Erreur"]
                    )
                )

    else:

        if optuna is None:

            st.error(
                "Installe Optuna avec pip install optuna."
            )

        trials = st.slider(
            "Nombre de trials par modèle",
            5, 100, 20, step=5
        )

        st.caption(
            "Validation temporelle expanding-window, "
            "jusqu'à 3 origines et horizon de 13 semaines. "
            "Objectif : minimiser le RMSE moyen."
        )

        if st.button(
            "🧠 Optimiser avec Optuna",
            type="primary",
            disabled=(optuna is None or not selected_models)
        ):

            optimized = {}
            errors = {}

            progress = st.progress(0)

            table = st.empty()

            for i, model in enumerate(selected_models, 1):

                try:

                    params, score = optimize_model(
                        model, y, trials
                    )

                    optimized[model] = params

                    st.session_state.optimization.setdefault(
                        product, {}
                    )[model] = {
                        "params": params,
                        "RMSE": score
                    }

                except Exception as exc:

                    errors[model] = str(exc)

                rows = []

                for m, result in st.session_state.optimization.get(
                    product, {}
                ).items():

                    rows.append({
                        "Modèle": m,
                        "RMSE": result["RMSE"],
                        "Paramètres": str(result["params"])
                    })

                if rows:

                    table.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True
                    )

                progress.progress(i / len(selected_models))

            st.session_state.best_params[product] = optimized

            progress.empty()

            if errors:

                st.warning("Échecs d'optimisation.")

                st.dataframe(
                    pd.DataFrame(
                        list(errors.items()),
                        columns=["Modèle", "Erreur"]
                    )
                )

            if optimized:

                st.success(
                    f"{len(optimized)} modèles optimisés."
                )

        optimized_params = st.session_state.best_params.get(
            product, {}
        )

        available = [
            m for m in selected_models
            if m in optimized_params
        ]

        if available and st.button(
            "📈 Prévoir avec les paramètres optimaux",
            type="primary"
        ):

            results, errors = execute_models(
                y,
                available,
                optimized_params
            )

            st.session_state.forecasts[product] = results
            st.session_state.errors[product] = errors

            st.success("Prévisions générées.")

            if errors:

                st.warning("Certains modèles ont échoué.")

                st.dataframe(
                    pd.DataFrame(
                        list(errors.items()),
                        columns=["Modèle", "Erreur"]
                    )
                )

    if product in st.session_state.optimization:

        st.markdown("### Résultats Optuna")

        rows = []

        for model, result in st.session_state.optimization[
            product
        ].items():

            rows.append({
                "Modèle": model,
                "RMSE validation": result["RMSE"],
                "Paramètres": str(result["params"])
            })

        st.dataframe(
            pd.DataFrame(rows).sort_values(
                "RMSE validation"
            ),
            use_container_width=True
        )


# ============================================================
# TAB 3: RESULTS AND 2026 EVALUATION
# ============================================================

with tab3:

    st.subheader("Évaluation des prévisions")

    results = st.session_state.forecasts.get(
        product, {}
    )

    if not results:

        st.info(
            "Lance les modèles dans l'onglet précédent."
        )

    else:

        forecast_dates = pd.date_range(
            y.index[-1],
            periods=HORIZON + 1,
            freq=weekly_freq
        )[1:]

        actual_aligned = actual.reindex(
            forecast_dates
        )

        fig = go.Figure()

        if actual_aligned.notna().any():

            fig.add_trace(
                go.Scatter(
                    x=actual_aligned.index,
                    y=actual_aligned.values,
                    name="Réel 2026",
                    mode="lines+markers",
                    line=dict(width=3, color="black")
                )
            )

        for model, prediction in results.items():

            fig.add_trace(
                go.Scatter(
                    x=forecast_dates,
                    y=prediction,
                    name=model,
                    mode="lines"
                )
            )

        fig.update_layout(
            template="plotly_white",
            height=520,
            hovermode="x unified",
            legend=dict(
                orientation="h",
                y=1.05
            ),
            xaxis_title="Date",
            yaxis_title="Ventes hebdomadaires"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Weekly comparison table
        weekly = pd.DataFrame({
            "Date": forecast_dates,
            "Réel 2026": actual_aligned.values
        })

        for model, prediction in results.items():

            weekly[model] = prediction

        st.markdown("### Comparaison hebdomadaire")

        st.dataframe(
            weekly,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Exporter les prévisions CSV",
            weekly.to_csv(
                index=False, sep=";"
            ).encode("utf-8-sig"),
            file_name="previsions_pharmacie_2026.csv",
            mime="text/csv"
        )

        # Performance metrics
        valid = actual_aligned.notna().values

        if valid.any():

            real = actual_aligned.values[valid]

            metric_rows = []
            volume_rows = []

            for model, prediction in results.items():

                prediction = np.asarray(prediction)

                pred_valid = prediction[valid]

                score = metrics(
                    real,
                    pred_valid
                )

                metric_rows.append({

                    "Modèle": model,

                    **score,

                    "Moyenne prédite": np.mean(prediction),

                    "Std prédite": np.std(prediction),

                    "Min prédit": np.min(prediction),

                    "Max prédit": np.max(prediction),

                    "Zéros prédits (%)":
                        np.mean(prediction == 0) * 100
                })

                volume_rows.append({

                    "Modèle": model,

                    "Total réel":
                        np.sum(real),

                    "Total prédit":
                        np.sum(pred_valid),

                    "Écart":
                        np.sum(pred_valid) - np.sum(real)
                })

            metric_df = pd.DataFrame(
                metric_rows
            ).sort_values("RMSE")

            st.markdown(
                "### Performance des modèles sur 2026"
            )

            st.dataframe(
                metric_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                "### Comparaison des volumes"
            )

            st.dataframe(
                pd.DataFrame(volume_rows),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"Évaluation sur {valid.sum()} semaines réelles disponibles. "
                "Les volumes comparés utilisent la même période."
            )

            st.download_button(
                "⬇️ Exporter les métriques",
                metric_df.to_csv(
                    index=False, sep=";"
                ).encode("utf-8-sig"),
                file_name="evaluation_2026.csv",
                mime="text/csv"
            )

        else:

            st.warning(
                "Aucune date réelle ne correspond aux dates prédites."
            )

        if st.session_state.errors.get(product):

            with st.expander("Journal des erreurs"):

                st.dataframe(
                    pd.DataFrame(
                        list(
                            st.session_state.errors[product].items()
                        ),
                        columns=["Modèle", "Erreur"]
                    )
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Pharmacy Forecasting Lab · Statistical forecasting environment. "
    "Forecasts are not purchase recommendations: stock, expiry dates, "
    "supplier lead times and service levels require a separate "
    "inventory optimization model."
)
