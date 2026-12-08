# -*- coding: utf-8 -*-
"""
app.py

Application Streamlit single-page de prévision des ventes hebdomadaires
de médicaments en pharmacie.

Fichiers attendus :
- Ventes2023-2024.xlsx
- Ventes2025.xlsx
- Ventes2026.xlsx

Colonnes attendues :
- Produit
- Quantité
- Date Vente

Format de date attendu : DD/MM/YYYY
"""

# =============================================================================
# Imports
# =============================================================================

import os
import json
import logging
import warnings
import unicodedata
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats as sp_stats

# Statsmodels
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.forecasting.theta import ThetaModel
    from statsmodels.tsa.seasonal import STL
    STATSMODELS_OK = True
except Exception:
    STATSMODELS_OK = False

# Prophet
try:
    from prophet import Prophet
    PROPHET_OK = True
except Exception:
    PROPHET_OK = False

# Optuna
try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_OK = True
except Exception:
    OPTUNA_OK = False

warnings.filterwarnings("ignore")

# Réduction des logs Prophet / cmdstanpy
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

st.set_page_config(
    page_title="Prévision des ventes pharmacie",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# Configuration globale
# =============================================================================

HIST_FILES = [
    "Ventes2023-2024.xlsx",
    "Ventes2025.xlsx",
]

TEST_FILE = "Ventes2026.xlsx"

HIST_START = pd.Timestamp("2023-01-01")
HIST_END = pd.Timestamp("2025-12-31")

TEST_START = pd.Timestamp("2026-01-01")

HORIZON = 52
SEASON_LENGTH = 52

# Fin de la période de comparaison 2026 : 52 semaines pleines
TEST_END = TEST_START + timedelta(days=HORIZON * 7 - 1)

MODEL_NAMES = [
    "Holt-Winters",
    "ARIMA",
    "SARIMA",
    "Prophet",
    "Theta",
    "Croston",
    "SBA",
    "TSB",
    "iMAPA",
]

DEFAULT_PARAMS = {
    "Holt-Winters": {
        "trend": "add",
        "seasonal": "add",
        "damped": True,
        "season_length": SEASON_LENGTH,
    },
    "ARIMA": {
        "p": 1,
        "d": 1,
        "q": 1,
    },
    "SARIMA": {
        "p": 1,
        "d": 1,
        "q": 1,
        "P": 1,
        "D": 1,
        "Q": 1,
        "m": SEASON_LENGTH,
    },
    "Prophet": {
        "seasonality_mode": "additive",
        "changepoint_prior_scale": 0.05,
        "seasonality_prior_scale": 10.0,
        "fourier_order": 5,
    },
    "Theta": {
        "theta": 1.0,
        "period": SEASON_LENGTH,
    },
    "Croston": {
        "alpha": 0.10,
    },
    "SBA": {
        "alpha": 0.10,
    },
    "TSB": {
        "alpha": 0.10,
        "beta": 0.10,
    },
    "iMAPA": {
        "alpha": 0.10,
        "levels": [1, 2, 4, 13],
    },
}


# =============================================================================
# Helpers généraux
# =============================================================================

def _unaccent(text: str) -> str:
    """Supprime les accents pour normaliser les noms de colonnes."""
    return "".join(
        c
        for c in unicodedata.normalize("NFD", str(text))
        if unicodedata.category(c) != "Mn"
    )


def format_num(x, decimals: int = 2) -> str:
    """Formatage lisible des nombres avec espaces comme séparateur de milliers."""
    try:
        if x is None:
            return "N/A"
        x = float(x)
        if np.isnan(x) or np.isinf(x):
            return "N/A"
        return f"{x:,.{decimals}f}".replace(",", " ")
    except Exception:
        return "N/A"


def format_int(x) -> str:
    """Formatage entier avec espaces."""
    try:
        return f"{int(x):,}".replace(",", " ")
    except Exception:
        return "0"


def normalize_params(model_name: str, params: dict) -> dict:
    """Normalise/complète les paramètres d'un modèle."""
    p = dict(params)

    if model_name == "Holt-Winters":
        p.setdefault("season_length", SEASON_LENGTH)
        if p.get("trend") == "none":
            p["trend"] = None
        if p.get("seasonal") == "none":
            p["seasonal"] = None

    elif model_name == "SARIMA":
        p.setdefault("m", SEASON_LENGTH)

    elif model_name == "Theta":
        p.setdefault("period", SEASON_LENGTH)

    elif model_name == "iMAPA":
        p.setdefault("levels", [1, 2, 4, 13])

    return p


# =============================================================================
# Normalisation et chargement des fichiers Excel
# =============================================================================

def _normalize_df_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise les colonnes attendues :
    Produit | Quantité | Date Vente
    """
    rename_map = {}

    for col in df.columns:
        col_clean = _unaccent(col).strip().lower().replace(" ", "_")

        if (
            "produit" in col_clean
            or "product" in col_clean
            or "medicament" in col_clean
        ):
            rename_map[col] = "produit"

        elif (
            "quantit" in col_clean
            or "qte" in col_clean
            or "qty" in col_clean
        ):
            rename_map[col] = "quantite"

        elif (
            ("date" in col_clean and "vente" in col_clean)
            or col_clean in ["date", "date_vente", "datevente"]
        ):
            rename_map[col] = "date"

    df = df.rename(columns=rename_map)

    required = {"produit", "quantite", "date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    df["produit"] = df["produit"].astype(str).str.strip()
    df["quantite"] = pd.to_numeric(df["quantite"], errors="coerce").fillna(0.0)

    # Lecture prioritaire au format DD/MM/YYYY
    parsed_date = pd.to_datetime(
        df["date"],
        format="%d/%m/%Y",
        errors="coerce",
        dayfirst=True,
    )

    # Fallback si certaines dates ne passent pas avec le format strict
    if parsed_date.isna().all():
        parsed_date = pd.to_datetime(
            df["date"],
            errors="coerce",
            dayfirst=True,
        )

    df["date"] = parsed_date
    df = df.dropna(subset=["produit", "date"])

    return df[["produit", "quantite", "date"]].copy()


@st.cache_data(show_spinner=False)
def load_excel_file(path: str):
    """Charge un fichier Excel local et normalise son contenu."""
    if not os.path.exists(path):
        return None

    try:
        df = pd.read_excel(path, engine="openpyxl")
        return _normalize_df_columns(df)
    except Exception as e:
        st.error(f"Erreur lors du chargement du fichier `{path}` : {e}")
        return None


@st.cache_data(show_spinner="Chargement des ventes historiques 2023-2025...")
def load_history() -> pd.DataFrame:
    """Charge et concatène les ventes historiques 2023-2025."""
    frames = []

    for file in HIST_FILES:
        df = load_excel_file(file)
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame(columns=["produit", "quantite", "date"])

    hist = pd.concat(frames, ignore_index=True)

    # Bornage strict de la période historique
    hist = hist[
        (hist["date"] >= HIST_START)
        & (hist["date"] <= HIST_END)
    ].copy()

    return hist


@st.cache_data(show_spinner="Chargement des ventes réelles 2026...")
def load_test() -> pd.DataFrame:
    """Charge les ventes réelles 2026 servant à l'évaluation finale."""
    df = load_excel_file(TEST_FILE)

    if df is None or df.empty:
        return pd.DataFrame(columns=["produit", "quantite", "date"])

    # On garde uniquement la fenêtre de comparaison 52 semaines
    df = df[
        (df["date"] >= TEST_START)
        & (df["date"] <= TEST_END)
    ].copy()

    return df


@st.cache_data(show_spinner=False)
def get_product_totals():
    """
    Retourne la liste alphabétique de tous les produits et le total
    des ventes cumulées 2023-2025 pour chaque produit.
    """
    hist = load_history()
    test = load_test()

    if not hist.empty:
        hist_totals = hist.groupby("produit")["quantite"].sum()
    else:
        hist_totals = pd.Series(dtype=float)

    test_products = set(test["produit"].unique()) if not test.empty else set()
    hist_products = set(hist_totals.index)

    all_products = sorted(hist_products.union(test_products))
    hist_totals = hist_totals.reindex(all_products, fill_value=0.0)

    return all_products, hist_totals.to_dict()


# =============================================================================
# Agrégation hebdomadaire
# =============================================================================

def aggregate_weekly(
    df_product: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp = None,
    horizon_weeks: int = None,
    pro_rate_last: bool = False,
) -> pd.DataFrame:
    """
    Agrège les ventes par semaines de 7 jours à partir de `start`.

    Règle de découpage :
    - semaine 1 : start -> start + 6 jours
    - semaine 2 : start + 7 -> start + 13 jours
    - etc.

    La dernière semaine peut être partielle si elle se termine à `end`.

    Parameters
    ----------
    df_product : ventes filtrées pour un produit
    start : début de la première semaine
    end : fin de la dernière semaine
    horizon_weeks : nombre de semaines à générer
    pro_rate_last : si True, proratiser la dernière semaine partielle
                    pour l'entraînement des modèles

    Returns
    -------
    DataFrame avec :
    - week_start
    - week_end
    - label
    - y
    - days_in_week
    """
    if end is None and horizon_weeks is not None:
        end = start + timedelta(days=horizon_weeks * 7 - 1)

    if end is None:
        raise ValueError("Vous devez fournir soit `end`, soit `horizon_weeks`.")

    if horizon_weeks is None:
        n_weeks = ((end - start).days // 7) + 1
    else:
        n_weeks = int(horizon_weeks)

    if n_weeks <= 0:
        return pd.DataFrame(
            columns=["week_start", "week_end", "label", "y", "days_in_week"]
        )

    week_starts = [start + timedelta(weeks=i) for i in range(n_weeks)]
    week_ends = [min(w + timedelta(days=6), end) for w in week_starts]

    days_in_week = np.array(
        [(e - w).days + 1 for w, e in zip(week_starts, week_ends)],
        dtype=float,
    )

    labels = [
        f"S{i + 1} {w:%d/%m/%Y}-{e:%d/%m/%Y}"
        for i, (w, e) in enumerate(zip(week_starts, week_ends))
    ]

    y = np.zeros(n_weeks, dtype=float)

    if df_product is not None and not df_product.empty:
        d = df_product[
            (df_product["date"] >= start)
            & (df_product["date"] <= end)
        ].copy()

        if not d.empty:
            week_idx = ((d["date"] - start).dt.days // 7).astype(int)
            d["week_idx"] = week_idx
            d = d[(d["week_idx"] >= 0) & (d["week_idx"] < n_weeks)]

            if not d.empty:
                sums = d.groupby("week_idx")["quantite"].sum()
                for idx, val in sums.items():
                    y[int(idx)] = float(val)

    # Option utile pour éviter qu'une dernière semaine partielle ne casse
    # l'entraînement des modèles.
    if pro_rate_last and n_weeks > 0 and days_in_week[-1] < 7:
        if y[-1] > 0:
            y[-1] = y[-1] * 7.0 / days_in_week[-1]

    return pd.DataFrame(
        {
            "week_start": week_starts,
            "week_end": week_ends,
            "label": labels,
            "y": y,
            "days_in_week": days_in_week,
        }
    )


@st.cache_data(show_spinner=False)
def get_product_data(selected_product: str):
    """
    Retourne pour un produit :
    - display_df : série historique affichée, avec dernière semaine réelle
    - model_df : série utilisée pour les modèles, dernière semaine éventuellement proratisée
    - actual_df : ventes réelles 2026 agrégées sur 52 semaines
    - future_df : support calendaire des prévisions 2026
    """
    hist = load_history()
    test = load_test()

    hist_prod = hist[hist["produit"] == selected_product].copy()
    test_prod = test[test["produit"] == selected_product].copy()

    display_df = aggregate_weekly(
        df_product=hist_prod,
        start=HIST_START,
        end=HIST_END,
        pro_rate_last=False,
    )

    model_df = aggregate_weekly(
        df_product=hist_prod,
        start=HIST_START,
        end=HIST_END,
        pro_rate_last=True,
    )

    actual_df = aggregate_weekly(
        df_product=test_prod,
        start=TEST_START,
        end=TEST_END,
        horizon_weeks=HORIZON,
        pro_rate_last=False,
    )

    future_df = actual_df[["week_start", "week_end", "label"]].copy()

    return display_df, model_df, actual_df, future_df


# =============================================================================
# Statistiques descriptives, intermittence, STL
# =============================================================================

def _stl_strengths(y: np.ndarray):
    """
    Calcule les forces de tendance et de saisonnalité à partir d'une
    décomposition STL.
    """
    try:
        if len(y) < 2 * SEASON_LENGTH:
            return np.nan, np.nan

        s = pd.Series(y)
        stl = STL(s, period=SEASON_LENGTH, robust=True).fit()

        resid = stl.resid.values
        trend = stl.trend.values
        seasonal = stl.seasonal.values

        var_resid = np.var(resid, ddof=1)
        var_trend_resid = np.var(trend + resid, ddof=1)
        var_seasonal_resid = np.var(seasonal + resid, ddof=1)

        trend_strength = (
            max(0.0, 1.0 - var_resid / var_trend_resid)
            if var_trend_resid > 0
            else 0.0
        )

        seasonal_strength = (
            max(0.0, 1.0 - var_resid / var_seasonal_resid)
            if var_seasonal_resid > 0
            else 0.0
        )

        return float(trend_strength), float(seasonal_strength)

    except Exception:
        return np.nan, np.nan


@st.cache_data(show_spinner=False)
def compute_series_stats(selected_product: str) -> dict:
    """Calcule les indicateurs clés de la série hebdomadaire."""
    _, model_df, _, _ = get_product_data(selected_product)
    y = model_df["y"].astype(float).values

    out = {}

    if len(y) == 0:
        return out

    out["mean"] = float(np.mean(y))
    out["var"] = float(np.var(y, ddof=1)) if len(y) > 1 else 0.0
    out["std"] = float(np.sqrt(out["var"]))
    out["median"] = float(np.median(y))
    out["min"] = float(np.min(y))
    out["max"] = float(np.max(y))

    out["skew"] = (
        float(sp_stats.skew(y, nan_policy="omit")) if len(y) > 2 else np.nan
    )
    out["kurtosis"] = (
        float(sp_stats.kurtosis(y, fisher=True, nan_policy="omit"))
        if len(y) > 3
        else np.nan
    )

    out["pct_zeros"] = float(np.mean(y == 0) * 100)

    positive = y[y > 0]

    if len(positive) > 0:
        mean_pos = float(np.mean(positive))
        std_pos = (
            float(np.std(positive, ddof=1)) if len(positive) > 1 else 0.0
        )

        if mean_pos > 0:
            out["cv"] = std_pos / mean_pos
            out["cv2"] = out["cv"] ** 2
        else:
            out["cv"] = np.nan
            out["cv2"] = np.nan

        # ADI : nombre moyen de périodes entre demandes positives
        out["adi"] = float(len(y) / len(positive))

    else:
        out["cv"] = np.nan
        out["cv2"] = np.nan
        out["adi"] = np.inf

    s = pd.Series(y)

    out["ac1"] = s.autocorr(1) if len(y) > 2 else np.nan
    out["ac52"] = s.autocorr(52) if len(y) > 52 else np.nan

    trend_strength, seasonal_strength = _stl_strengths(y)
    out["trend_strength"] = trend_strength
    out["seasonal_strength"] = seasonal_strength

    return out


def render_metric_grid(items: list, chunk_size: int = 4):
    """Affiche une grille de st.metric."""
    for i in range(0, len(items), chunk_size):
        cols = st.columns(chunk_size)
        for col, (label, value) in zip(cols, items[i:i + chunk_size]):
            col.metric(label=label, value=value)


# =============================================================================
# Fonctions de prévision : fallbacks et modèles intermittents
# =============================================================================

def _clip_forecast(pred, horizon: int) -> np.ndarray:
    """Nettoie et borne les prévisions."""
    pred = np.asarray(pred, dtype=float)

    if len(pred) < horizon:
        pred = np.pad(pred, (0, horizon - len(pred)), constant_values=0.0)
    else:
        pred = pred[:horizon]

    pred[~np.isfinite(pred)] = 0.0
    return np.clip(pred, 0.0, None)


def _seasonal_naive(y: np.ndarray, horizon: int, season_length: int = 52) -> np.ndarray:
    """Fallback saisonnier simple."""
    y = np.asarray(y, dtype=float)

    if len(y) == 0:
        return np.zeros(horizon)

    if len(y) >= season_length:
        last_season = y[-season_length:]
        repeats = int(np.ceil(horizon / season_length))
        return np.tile(last_season, repeats)[:horizon]

    if len(y) >= 8:
        return np.full(horizon, float(np.mean(y[-8:])))

    return np.full(horizon, float(np.mean(y)))


def _croston_sba_forecast(
    y: np.ndarray,
    horizon: int,
    alpha: float = 0.1,
    variant: str = "croston",
) -> np.ndarray:
    """
    Croston / SBA pour demandes intermittentes.

    La variante SBA applique le facteur de correction :
    forecast = (1 - alpha / 2) * z / q
    """
    y = np.asarray(y, dtype=float)

    if len(y) == 0:
        return np.zeros(horizon)

    positive_idx = np.where(y > 0)[0]

    if len(positive_idx) == 0:
        return np.zeros(horizon)

    z = float(y[positive_idx[0]])  # niveau de la demande
    q = 1.0                          # intervalle estimé entre demandes
    periods_since_last_demand = 0

    for t in range(positive_idx[0] + 1, len(y)):
        periods_since_last_demand += 1

        if y[t] > 0:
            q = alpha * periods_since_last_demand + (1 - alpha) * q
            z = alpha * float(y[t]) + (1 - alpha) * z
            periods_since_last_demand = 0

    forecast = z / max(q, 1e-8)

    if variant.lower() == "sba":
        forecast *= (1.0 - alpha / 2.0)

    if not np.isfinite(forecast) or forecast <= 0:
        return np.zeros(horizon)

    return np.full(horizon, float(forecast))


def _tsb_forecast(
    y: np.ndarray,
    horizon: int,
    alpha: float = 0.1,
    beta: float = 0.1,
) -> np.ndarray:
    """
    TSB : Teunter-Syntetos-Babai.

    Maintient :
    - z : taille moyenne de la demande
    - p : probabilité de demande
    """
    y = np.asarray(y, dtype=float)

    if len(y) == 0:
        return np.zeros(horizon)

    positive_idx = np.where(y > 0)[0]

    if len(positive_idx) == 0:
        return np.zeros(horizon)

    z = float(y[positive_idx[0]])
    p = 1.0

    for t in range(positive_idx[0] + 1, len(y)):
        demand_occurred = 1.0 if y[t] > 0 else 0.0

        p = beta * demand_occurred + (1 - beta) * p

        if demand_occurred > 0:
            z = alpha * float(y[t]) + (1 - alpha) * z

    forecast = max(float(p), 0.0) * max(float(z), 0.0)

    if not np.isfinite(forecast) or forecast <= 0:
        return np.zeros(horizon)

    return np.full(horizon, forecast)


def _imap_forecast(
    y: np.ndarray,
    horizon: int,
    alpha: float = 0.1,
    levels=None,
) -> np.ndarray:
    """
    iMAPA : Intermittent Multiple Aggregation Prediction Algorithm.

    Principe :
    - agréger la série hebdomadaire à plusieurs niveaux : 1, 2, 4, 13 semaines
    - prévoir chaque niveau agrégé avec SBA
    - désagréger les prévisions
    - combiner par moyenne
    """
    y = np.asarray(y, dtype=float)

    if levels is None:
        levels = [1, 2, 4, 13]

    if len(y) == 0:
        return np.zeros(horizon)

    forecasts = []

    for L in levels:
        L = int(L)

        if L <= 0:
            continue

        if L == 1:
            f = _croston_sba_forecast(y, horizon, alpha=alpha, variant="sba")
            forecasts.append(f)
            continue

        usable = (len(y) // L) * L

        # On demande un minimum d'observations agrégées pour stabiliser
        if usable < L * 8:
            continue

        y_agg = y[-usable:].reshape(-1, L).sum(axis=1)

        h_agg = int(np.ceil(horizon / L))
        f_agg = _croston_sba_forecast(y_agg, h_agg, alpha=alpha, variant="sba")

        f_week = np.repeat(f_agg / float(L), L)[:horizon]
        forecasts.append(f_week)

    if not forecasts:
        return _croston_sba_forecast(y, horizon, alpha=alpha, variant="sba")

    return np.mean(np.vstack(forecasts), axis=0)


# =============================================================================
# Wrappers des 9 modèles
# =============================================================================

def _holt_winters_forecast(train_df: pd.DataFrame, params: dict, horizon: int) -> np.ndarray:
    if not STATSMODELS_OK:
        raise ImportError("statsmodels n'est pas installé.")

    y = train_df["y"].astype(float).values

    if len(y) == 0 or np.nansum(y) == 0:
        return np.zeros(horizon)

    trend = params.get("trend", "add")
    seasonal = params.get("seasonal", "add")
    damped = bool(params.get("damped", True))

    if trend == "none":
        trend = None
    if seasonal == "none":
        seasonal = None

    # Le multiplicatif est instable avec des zéros.
    if np.min(y) <= 0:
        if trend == "mul":
            trend = "add"
        if seasonal == "mul":
            seasonal = "add"

    season_length = SEASON_LENGTH if seasonal is not None else None

    model = ExponentialSmoothing(
        y,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=season_length,
        damped_trend=bool(damped) if trend is not None else False,
    )

    fit = model.fit(optimized=True, remove_bias=False)
    return fit.forecast(horizon)


def _arima_forecast(train_df: pd.DataFrame, params: dict, horizon: int) -> np.ndarray:
    if not STATSMODELS_OK:
        raise ImportError("statsmodels n'est pas installé.")

    y = train_df["y"].astype(float).values

    order = (
        int(params.get("p", 1)),
        int(params.get("d", 1)),
        int(params.get("q", 1)),
    )

    model = ARIMA(
        y,
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    res = model.fit()
    return res.forecast(horizon)


def _sarima_forecast(train_df: pd.DataFrame, params: dict, horizon: int) -> np.ndarray:
    if not STATSMODELS_OK:
        raise ImportError("statsmodels n'est pas installé.")

    y = train_df["y"].astype(float).values

    order = (
        int(params.get("p", 1)),
        int(params.get("d", 1)),
        int(params.get("q", 1)),
    )

    seasonal_order = (
        int(params.get("P", 1)),
        int(params.get("D", 1)),
        int(params.get("Q", 1)),
        int(params.get("m", SEASON_LENGTH)),
    )

    model = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    res = model.fit(disp=False)
    return res.forecast(horizon)


def _prophet_forecast(train_df: pd.DataFrame, params: dict, horizon: int) -> np.ndarray:
    if not PROPHET_OK:
        raise ImportError("Prophet n'est pas installé.")

    df = train_df[["week_start", "y"]].rename(columns={"week_start": "ds"}).copy()
    df["y"] = df["y"].astype(float)

    if len(df) == 0 or df["y"].abs().sum() == 0:
        return np.zeros(horizon)

    m = Prophet(
        seasonality_mode=params.get("seasonality_mode", "additive"),
        changepoint_prior_scale=float(params.get("changepoint_prior_scale", 0.05)),
        seasonality_prior_scale=float(params.get("seasonality_prior_scale", 10.0)),
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        uncertainty_samples=0,
    )

    # Saisonnalité annuelle adaptée à une série hebdomadaire
    m.add_seasonality(
        name="yearly",
        period=365.25,
        fourier_order=int(params.get("fourier_order", 5)),
    )

    m.fit(df)

    last_date = pd.to_datetime(df["ds"].iloc[-1])
    future_dates = [last_date + timedelta(days=7 * (i + 1)) for i in range(horizon)]
    future = pd.DataFrame({"ds": future_dates})

    pred = m.predict(future)["yhat"].values
    return pred


def _theta_forecast(train_df: pd.DataFrame, params: dict, horizon: int) -> np.ndarray:
    if not STATSMODELS_OK:
        raise ImportError("statsmodels n'est pas installé.")

    y = train_df["y"].astype(float).values

    theta = params.get("theta", None)

    try:
        if theta is not None:
            model = ThetaModel(
                y,
                period=SEASON_LENGTH,
                theta=float(theta),
                diff=True,
            )
        else:
            model = ThetaModel(
                y,
                period=SEASON_LENGTH,
                diff=True,
            )

        res = model.fit()
        return res.forecast(horizon)

    except TypeError:
        # Fallback si la version de statsmodels n'accepte pas certains paramètres
        model = ThetaModel(y, period=SEASON_LENGTH)
        res = model.fit()
        return res.forecast(horizon)


def fit_forecast_model(
    model_name: str,
    train_df: pd.DataFrame,
    params: dict,
    horizon: int = HORIZON,
) -> np.ndarray:
    """
    Fonction unifiée d'entraînement / prévision.
    En cas d'échec du modèle, un fallback saisonnier est utilisé.
    """
    params = normalize_params(model_name, params)

    y = train_df["y"].astype(float).values

    if len(y) == 0 or np.nansum(y) == 0:
        return np.zeros(horizon)

    try:
        if model_name == "Holt-Winters":
            pred = _holt_winters_forecast(train_df, params, horizon)

        elif model_name == "ARIMA":
            pred = _arima_forecast(train_df, params, horizon)

        elif model_name == "SARIMA":
            pred = _sarima_forecast(train_df, params, horizon)

        elif model_name == "Prophet":
            pred = _prophet_forecast(train_df, params, horizon)

        elif model_name == "Theta":
            pred = _theta_forecast(train_df, params, horizon)

        elif model_name == "Croston":
            pred = _croston_sba_forecast(
                y,
                horizon,
                alpha=float(params.get("alpha", 0.1)),
                variant="croston",
            )

        elif model_name == "SBA":
            pred = _croston_sba_forecast(
                y,
                horizon,
                alpha=float(params.get("alpha", 0.1)),
                variant="sba",
            )

        elif model_name == "TSB":
            pred = _tsb_forecast(
                y,
                horizon,
                alpha=float(params.get("alpha", 0.1)),
                beta=float(params.get("beta", 0.1)),
            )

        elif model_name == "iMAPA":
            pred = _imap_forecast(
                y,
                horizon,
                alpha=float(params.get("alpha", 0.1)),
                levels=params.get("levels", [1, 2, 4, 13]),
            )

        else:
            raise ValueError(f"Modèle inconnu : {model_name}")

    except Exception:
        # Fallback robuste pour assurer la continuité de l'application
        pred = _seasonal_naive(y, horizon)

    return _clip_forecast(pred, horizon)


def run_forecasts_parallel(
    train_df: pd.DataFrame,
    params_by_model: dict,
    horizon: int = HORIZON,
) -> dict:
    """
    Exécute les prévisions des modèles en parallèle avec ThreadPoolExecutor.
    """
    results = {}

    if not params_by_model:
        return results

    max_workers = min(len(params_by_model), max(1, os.cpu_count() or 4))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                fit_forecast_model,
                name,
                train_df,
                params,
                horizon,
            ): name
            for name, params in params_by_model.items()
        }

        for future in as_completed(futures):
            name = futures[future]

            try:
                pred = future.result()
            except Exception:
                pred = _seasonal_naive(train_df["y"].values, horizon)

            results[name] = _clip_forecast(pred, horizon)

    return results


# =============================================================================
# Métriques d'évaluation
# =============================================================================

def compute_single_metric(actual, pred, metric: str = "sMAPE") -> float:
    """Métrique simple pour la validation Optuna."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)

    if len(actual) == 0:
        return np.nan

    if metric.upper() == "RMSE":
        return float(np.sqrt(np.mean((actual - pred) ** 2)))

    # sMAPE par défaut
    denom = np.abs(actual) + np.abs(pred)

    if np.all(denom == 0):
        return 0.0

    return float(
        np.mean(np.where(denom > 0, 2.0 * np.abs(actual - pred) / denom, 0.0)) * 100
    )


def compute_performance_metrics(actual, pred) -> dict:
    """Calcule les métriques de performance sur 2026."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)

    err = pred - actual
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    mask = actual > 0
    if mask.any():
        mape = float(np.mean(abs_err[mask] / actual[mask]) * 100)
    else:
        mape = np.nan

    denom = np.abs(actual) + np.abs(pred)
    if np.all(denom == 0):
        smape = 0.0
    else:
        smape = float(np.mean(np.where(denom > 0, 2 * abs_err / denom, 0.0)) * 100)

    sum_actual = float(np.sum(actual))
    if sum_actual > 0:
        wape = float(np.sum(abs_err) / sum_actual * 100)
    else:
        wape = np.nan

    bias = float(np.mean(err))

    pred_rounded = np.round(pred)
    pct_zero_pred = float(np.mean(pred_rounded <= 0) * 100)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "sMAPE (%)": smape,
        "WAPE (%)": wape,
        "Bias": bias,
        "Moyenne prédite": float(np.mean(pred)),
        "Écart-type prédit": float(np.std(pred, ddof=1)) if len(pred) > 1 else 0.0,
        "Min prédit": float(np.min(pred)),
        "Max prédit": float(np.max(pred)),
        "% zéros prédits": pct_zero_pred,
    }


# =============================================================================
# Validation Rolling-Origin
# =============================================================================

def rolling_origin_cv(
    model_name: str,
    params: dict,
    y: np.ndarray,
    h: int = 4,
    n_folds: int = 5,
    metric: str = "sMAPE",
) -> float:
    """
    Validation Rolling-Origin / Time Series Cross-Validation.

    Les folds sont construits en remontant depuis la fin de la série :
    - fold 1 : train jusqu'à n-h, validation h
    - fold 2 : train jusqu'à n-2h, validation h
    - etc.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)

    if n < 60:
        return 1e6

    scores = []

    for i in range(int(n_folds)):
        test_end = n - i * h
        train_end = test_end - h

        min_train = max(52, h + 10)

        if train_end < min_train:
            break

        train_y = y[:train_end]
        val_y = y[train_end:test_end]

        if len(val_y) == 0:
            break

        # Dates artificielles régulières pour les modèles qui en ont besoin
        dates = pd.date_range(
            start=HIST_START,
            periods=train_end,
            freq="7D",
        )

        train_df = pd.DataFrame(
            {
                "week_start": dates,
                "y": train_y,
            }
        )

        pred = fit_forecast_model(model_name, train_df, params, len(val_y))
        score = compute_single_metric(val_y, pred, metric=metric)

        if np.isfinite(score):
            scores.append(score)

    if not scores:
        return 1e6

    return float(np.mean(scores))


# =============================================================================
# Optuna : suggestion d'hyperparamètres
# =============================================================================

def suggest_optuna_params(trial, model_name: str) -> dict:
    """Définit l'espace de recherche Optuna par modèle."""
    if model_name == "Holt-Winters":
        return {
            "trend": trial.suggest_categorical("trend", ["add", "mul", "none"]),
            "seasonal": trial.suggest_categorical("seasonal", ["add", "mul", "none"]),
            "damped": trial.suggest_categorical("damped", [True, False]),
        }

    if model_name == "ARIMA":
        return {
            "p": trial.suggest_int("p", 0, 3),
            "d": trial.suggest_int("d", 0, 2),
            "q": trial.suggest_int("q", 0, 3),
        }

    if model_name == "SARIMA":
        return {
            "p": trial.suggest_int("p", 0, 2),
            "d": trial.suggest_int("d", 0, 1),
            "q": trial.suggest_int("q", 0, 2),
            "P": trial.suggest_int("P", 0, 1),
            "D": trial.suggest_int("D", 0, 1),
            "Q": trial.suggest_int("Q", 0, 1),
            "m": SEASON_LENGTH,
        }

    if model_name == "Prophet":
        return {
            "seasonality_mode": trial.suggest_categorical(
                "seasonality_mode",
                ["additive", "multiplicative"],
            ),
            "changepoint_prior_scale": trial.suggest_float(
                "changepoint_prior_scale",
                0.001,
                0.5,
                log=True,
            ),
            "seasonality_prior_scale": trial.suggest_float(
                "seasonality_prior_scale",
                0.01,
                10.0,
                log=True,
            ),
            "fourier_order": trial.suggest_int("fourier_order", 2, 8),
        }

    if model_name == "Theta":
        return {
            "theta": trial.suggest_float("theta", 0.1, 3.0),
            "period": SEASON_LENGTH,
        }

    if model_name == "Croston":
        return {
            "alpha": trial.suggest_float("alpha", 0.01, 0.5, log=True),
        }

    if model_name == "SBA":
        return {
            "alpha": trial.suggest_float("alpha", 0.01, 0.5, log=True),
        }

    if model_name == "TSB":
        return {
            "alpha": trial.suggest_float("alpha", 0.01, 0.5, log=True),
            "beta": trial.suggest_float("beta", 0.01, 0.5, log=True),
        }

    if model_name == "iMAPA":
        return {
            "alpha": trial.suggest_float("alpha", 0.01, 0.5, log=True),
            "levels": [1, 2, 4, 13],
        }

    raise ValueError(f"Modèle inconnu : {model_name}")


# =============================================================================
# Graphiques
# =============================================================================

def plot_history(display_df: pd.DataFrame, selected_product: str) -> go.Figure:
    """Graphique Plotly de la série historique hebdomadaire."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=display_df["week_start"],
            y=display_df["y"],
            mode="lines+markers",
            name="Ventes hebdomadaires",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=5),
            customdata=display_df["label"],
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                "Ventes : %{y:.1f}<extra></extra>"
            ),
        )
    )

    if len(display_df) > 0 and display_df["days_in_week"].iloc[-1] < 7:
        fig.add_annotation(
            x=display_df["week_start"].iloc[-1],
            y=display_df["y"].iloc[-1],
            text="Dernière semaine partielle",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-40,
        )

    fig.update_layout(
        title=f"Évolution hebdomadaire des ventes – {selected_product} (2023-2025)",
        xaxis_title="Semaine",
        yaxis_title="Quantité vendue",
        height=480,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=60, b=40),
    )

    return fig


def plot_forecasts_vs_actual(
    future_df: pd.DataFrame,
    actual: np.ndarray,
    forecasts: dict,
    selected_product: str,
) -> go.Figure:
    """Graphique comparatif prévisions vs réel 2026."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=future_df["week_start"],
            y=actual,
            mode="lines+markers",
            name="Réel 2026",
            line=dict(color="black", width=3),
            marker=dict(size=6),
            customdata=future_df["label"],
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                "Réel : %{y:.1f}<extra></extra>"
            ),
        )
    )

    models_to_plot = [m for m in MODEL_NAMES if m in forecasts]

    for model_name in models_to_plot:
        fig.add_trace(
            go.Scatter(
                x=future_df["week_start"],
                y=forecasts[model_name],
                mode="lines",
                name=model_name,
                line=dict(width=2, dash="dash"),
                customdata=future_df["label"],
                hovertemplate=(
                    "<b>" + model_name + "</b><br>"
                    "%{customdata}<br>"
                    "Prévision : %{y:.1f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"Prévisions 52 semaines vs ventes réelles 2026 – {selected_product}",
        xaxis_title="Semaine",
        yaxis_title="Quantité",
        height=560,
        legend_title="Modèles",
        hovermode="x unified",
        margin=dict(l=40, r=20, t=70, b=40),
    )

    return fig


# =============================================================================
# Interface Streamlit
# =============================================================================

st.title("💊 Prévision hebdomadaire des ventes en pharmacie")
st.markdown(
    """
    Application professionnelle de prévision des ventes de médicaments :
    analyse historique 2023-2025, modélisation par 9 méthodes, optimisation Optuna,
    puis évaluation sur les ventes réelles 2026.
    """
)

# -----------------------------------------------------------------------------
# Vérification des dépendances
# -----------------------------------------------------------------------------

dependency_messages = []

if not STATSMODELS_OK:
    dependency_messages.append(
        "⚠️ `statsmodels` n'est pas installé. Plusieurs modèles statistiques utiliseront un fallback."
    )

if not PROPHET_OK:
    dependency_messages.append(
        "⚠️ `prophet` n'est pas installé. Le modèle Prophet utilisera un fallback."
    )

if not OPTUNA_OK:
    dependency_messages.append(
        "⚠️ `optuna` n'est pas installé. Le mode d'optimisation automatique est désactivé."
    )

if dependency_messages:
    st.warning("\n".join(dependency_messages))

# -----------------------------------------------------------------------------
# Chargement des données
# -----------------------------------------------------------------------------

products, totals = get_product_totals()

if not products:
    st.error(
        "Aucun produit trouvé. Vérifiez la présence des fichiers Excel et le format des colonnes."
    )
    st.stop()

selected_product = st.selectbox(
    label="Sélectionnez un médicament",
    options=products,
    index=0,
    format_func=lambda p: f"{p} (Total 2023-2025 : {format_int(totals.get(p, 0))} unités)",
)

# Nettoyage du session_state si changement de produit
if "current_product" not in st.session_state:
    st.session_state.current_product = selected_product
elif st.session_state.current_product != selected_product:
    for key in ["forecasts", "forecast_params", "forecast_mode", "best_params"]:
        st.session_state.pop(key, None)
    st.session_state.current_product = selected_product

# Données produit
display_df, model_df, actual_df, future_df = get_product_data(selected_product)
actual = actual_df["y"].astype(float).values[:HORIZON]

# -----------------------------------------------------------------------------
# Section 1 : analyse exploratoire
# -----------------------------------------------------------------------------

st.subheader("📊 Analyse exploratoire de la série historique 2023-2025")

st.plotly_chart(
    plot_history(display_df, selected_product),
    use_container_width=True,
)

stats_dict = compute_series_stats(selected_product)

if stats_dict:
    st.markdown("#### Indicateurs classiques")
    render_metric_grid(
        [
            ("Moyenne", format_num(stats_dict.get("mean"), 2)),
            ("Variance", format_num(stats_dict.get("var"), 2)),
            ("Écart-type", format_num(stats_dict.get("std"), 2)),
            ("Médiane", format_num(stats_dict.get("median"), 2)),
            ("Minimum", format_num(stats_dict.get("min"), 2)),
            ("Maximum", format_num(stats_dict.get("max"), 2)),
        ],
        chunk_size=6,
    )

    st.markdown("#### Distribution")
    render_metric_grid(
        [
            ("Skewness", format_num(stats_dict.get("skew"), 3)),
            ("Kurtosis", format_num(stats_dict.get("kurtosis"), 3)),
        ],
        chunk_size=4,
    )

    st.markdown("#### Intermittence (typologie Syntetos-Boylan)")
    render_metric_grid(
        [
            ("% de zéros", format_num(stats_dict.get("pct_zeros"), 2) + " %"),
            ("CV", format_num(stats_dict.get("cv"), 3)),
            ("CV²", format_num(stats_dict.get("cv2"), 3)),
            ("ADI", format_num(stats_dict.get("adi"), 2)),
        ],
        chunk_size=4,
    )

    st.markdown("#### Dynamique temporelle")
    render_metric_grid(
        [
            ("Autocorrélation lag 1", format_num(stats_dict.get("ac1"), 3)),
            ("Autocorrélation lag 52", format_num(stats_dict.get("ac52"), 3)),
            ("Force de tendance", format_num(stats_dict.get("trend_strength"), 3)),
            ("Force de saisonnalité", format_num(stats_dict.get("seasonal_strength"), 3)),
        ],
        chunk_size=4,
    )

else:
    st.info("Pas assez de données pour calculer les statistiques.")

# -----------------------------------------------------------------------------
# Section 2 : configuration et optimisation des modèles
# -----------------------------------------------------------------------------

st.subheader("⚙️ Configuration et optimisation des modèles")

tab_manual, tab_optuna = st.tabs(
    [
        "🎛️ Mode Manuel",
        "🧠 Optimisation automatique (Optuna)",
    ]
)

# -------------------------
# Mode manuel
# -------------------------

with tab_manual:
    selected_models_manual = st.multiselect(
        "Modèles à exécuter",
        options=MODEL_NAMES,
        default=MODEL_NAMES,
    )

    with st.expander("Holt-Winters", expanded=False):
        hw_trend = st.selectbox(
            "Tendance",
            options=["add", "mul", "none"],
            index=0,
            key="hw_trend",
        )
        hw_seasonal = st.selectbox(
            "Saisonnalité",
            options=["add", "mul", "none"],
            index=0,
            key="hw_seasonal",
        )
        hw_damped = st.checkbox(
            "Tendance amortie",
            value=True,
            key="hw_damped",
        )

    with st.expander("ARIMA", expanded=False):
        c1, c2, c3 = st.columns(3)
        arima_p = c1.number_input("p", 0, 5, 1, step=1, key="arima_p")
        arima_d = c2.number_input("d", 0, 2, 1, step=1, key="arima_d")
        arima_q = c3.number_input("q", 0, 5, 1, step=1, key="arima_q")

    with st.expander("SARIMA", expanded=False):
        c1, c2, c3 = st.columns(3)
        sarima_p = c1.number_input("p", 0, 3, 1, step=1, key="sarima_p")
        sarima_d = c2.number_input("d", 0, 2, 1, step=1, key="sarima_d")
        sarima_q = c3.number_input("q", 0, 3, 1, step=1, key="sarima_q")

        c4, c5, c6 = st.columns(3)
        sarima_P = c4.number_input("P", 0, 2, 1, step=1, key="sarima_P")
        sarima_D = c5.number_input("D", 0, 2, 1, step=1, key="sarima_D")
        sarima_Q = c6.number_input("Q", 0, 2, 1, step=1, key="sarima_Q")

    with st.expander("Prophet", expanded=False):
        prophet_mode = st.selectbox(
            "Saisonnalité",
            options=["additive", "multiplicative"],
            index=0,
            key="prophet_mode",
        )
        prophet_changepoint = st.slider(
            "changepoint_prior_scale",
            0.001,
            0.5,
            0.05,
            0.001,
            key="prophet_changepoint",
        )
        prophet_seasonality_prior = st.slider(
            "seasonality_prior_scale",
            0.01,
            10.0,
            10.0,
            0.01,
            key="prophet_seasonality_prior",
        )
        prophet_fourier = st.number_input(
            "fourier_order",
            1,
            10,
            5,
            step=1,
            key="prophet_fourier",
        )

    with st.expander("Theta", expanded=False):
        theta_value = st.number_input(
            "theta",
            0.1,
            3.0,
            1.0,
            step=0.1,
            key="theta_value",
        )

    with st.expander("Croston", expanded=False):
        croston_alpha = st.slider(
            "alpha",
            0.01,
            0.5,
            0.10,
            0.01,
            key="croston_alpha",
        )

    with st.expander("SBA", expanded=False):
        sba_alpha = st.slider(
            "alpha",
            0.01,
            0.5,
            0.10,
            0.01,
            key="sba_alpha",
        )

    with st.expander("TSB", expanded=False):
        tsb_alpha = st.slider(
            "alpha",
            0.01,
            0.5,
            0.10,
            0.01,
            key="tsb_alpha",
        )
        tsb_beta = st.slider(
            "beta",
            0.01,
            0.5,
            0.10,
            0.01,
            key="tsb_beta",
        )

    with st.expander("iMAPA", expanded=False):
        imapa_alpha = st.slider(
            "alpha",
            0.01,
            0.5,
            0.10,
            0.01,
            key="imap_alpha",
        )
        imapa_levels = st.multiselect(
            "Niveaux d'agrégation (semaines)",
            options=[1, 2, 4, 13, 26],
            default=[1, 2, 4, 13],
            key="imap_levels",
        )

    run_manual = st.button(
        "🚀 Lancer les prévisions (52 semaines)",
        type="primary",
        use_container_width=True,
    )

    if run_manual:
        if not selected_models_manual:
            st.warning("Sélectionnez au moins un modèle.")
        else:
            params_by_model = {}

            if "Holt-Winters" in selected_models_manual:
                params_by_model["Holt-Winters"] = {
                    "trend": hw_trend,
                    "seasonal": hw_seasonal,
                    "damped": hw_damped,
                }

            if "ARIMA" in selected_models_manual:
                params_by_model["ARIMA"] = {
                    "p": int(arima_p),
                    "d": int(arima_d),
                    "q": int(arima_q),
                }

            if "SARIMA" in selected_models_manual:
                params_by_model["SARIMA"] = {
                    "p": int(sarima_p),
                    "d": int(sarima_d),
                    "q": int(sarima_q),
                    "P": int(sarima_P),
                    "D": int(sarima_D),
                    "Q": int(sarima_Q),
                    "m": SEASON_LENGTH,
                }

            if "Prophet" in selected_models_manual:
                params_by_model["Prophet"] = {
                    "seasonality_mode": prophet_mode,
                    "changepoint_prior_scale": float(prophet_changepoint),
                    "seasonality_prior_scale": float(prophet_seasonality_prior),
                    "fourier_order": int(prophet_fourier),
                }

            if "Theta" in selected_models_manual:
                params_by_model["Theta"] = {
                    "theta": float(theta_value),
                    "period": SEASON_LENGTH,
                }

            if "Croston" in selected_models_manual:
                params_by_model["Croston"] = {
                    "alpha": float(croston_alpha),
                }

            if "SBA" in selected_models_manual:
                params_by_model["SBA"] = {
                    "alpha": float(sba_alpha),
                }

            if "TSB" in selected_models_manual:
                params_by_model["TSB"] = {
                    "alpha": float(tsb_alpha),
                    "beta": float(tsb_beta),
                }

            if "iMAPA" in selected_models_manual:
                params_by_model["iMAPA"] = {
                    "alpha": float(imapa_alpha),
                    "levels": imapa_levels if imapa_levels else [1],
                }

            with st.spinner("Entraînement et prévision parallèles des modèles..."):
                forecasts = run_forecasts_parallel(
                    train_df=model_df,
                    params_by_model=params_by_model,
                    horizon=HORIZON,
                )

            st.session_state["forecasts"] = forecasts
            st.session_state["forecast_params"] = params_by_model
            st.session_state["forecast_mode"] = "Manuel"

            st.success("Prévisions générées avec les paramètres manuels.")

# -------------------------
# Mode Optuna
# -------------------------

with tab_optuna:
    if not OPTUNA_OK:
        st.error("Optuna n'est pas installé. Installez-le avec : `pip install optuna`.")
    else:
        st.markdown(
            """
            Optimisation individuelle de chaque modèle par **Rolling-Origin Cross-Validation**
            sur la période 2023-2025.

            ⚠️ L'optimisation peut être coûteuse en temps, en particulier pour SARIMA.
            """
        )

        c1, c2, c3, c4 = st.columns(4)

        n_trials = c1.number_input(
            "Nombre de trials par modèle",
            min_value=1,
            max_value=200,
            value=5,
            step=1,
        )

        cv_h = c2.number_input(
            "Horizon CV (semaines)",
            min_value=1,
            max_value=13,
            value=4,
            step=1,
        )

        n_folds = c3.number_input(
            "Nombre de folds",
            min_value=1,
            max_value=12,
            value=5,
            step=1,
        )

        cv_metric = c4.selectbox(
            "Métrique de validation",
            options=["sMAPE", "RMSE"],
            index=0,
        )

        models_to_optimize = st.multiselect(
            "Modèles à optimiser",
            options=MODEL_NAMES,
            default=MODEL_NAMES,
        )

        optimize_button = st.button(
            "🧠 Optimiser les hyperparamètres avec Optuna",
            type="secondary",
            use_container_width=True,
            disabled=not OPTUNA_OK,
        )

        if optimize_button:
            if not models_to_optimize:
                st.warning("Sélectionnez au moins un modèle à optimiser.")
            else:
                # Série utilisée pour la validation.
                # Si la dernière semaine historique est partielle et proratisée,
                # on préfère ne pas l'inclure dans les folds de validation.
                y_cv = model_df["y"].astype(float).values

                if len(model_df) > 0 and model_df["days_in_week"].iloc[-1] < 7:
                    y_cv = y_cv[:-1]

                best_results = {}

                total_steps = len(models_to_optimize) * int(n_trials)
                counter = {"done": 0}

                progress_bar = st.progress(0.0, text="Initialisation de l'optimisation...")

                for model_name in models_to_optimize:
                    study = optuna.create_study(
                        direction="minimize",
                        sampler=TPESampler(seed=42),
                    )

                    def objective(trial, model_name=model_name):
                        params = suggest_optuna_params(trial, model_name)
                        params = normalize_params(model_name, params)

                        return rolling_origin_cv(
                            model_name=model_name,
                            params=params,
                            y=y_cv,
                            h=int(cv_h),
                            n_folds=int(n_folds),
                            metric=cv_metric,
                        )

                    def callback(study, trial, model_name=model_name):
                        counter["done"] += 1
                        progress = counter["done"] / max(total_steps, 1)

                        try:
                            best_val = study.best_value
                            txt = (
                                f"{model_name} – trial {trial.number + 1}/{n_trials} "
                                f"– meilleur score : {best_val:.3f}"
                            )
                        except Exception:
                            txt = f"{model_name} – trial {trial.number + 1}/{n_trials}"

                        progress_bar.progress(progress, text=txt)

                    study.optimize(
                        objective,
                        n_trials=int(n_trials),
                        callbacks=[callback],
                        show_progress_bar=False,
                    )

                    best_results[model_name] = {
                        "score": float(study.best_value),
                        "params": normalize_params(model_name, study.best_params),
                    }

                st.session_state["best_params"] = best_results
                st.success("Optimisation terminée.")

        if "best_params" in st.session_state and st.session_state["best_params"]:
            st.markdown("#### Meilleurs hyperparamètres trouvés")

            rows = []
            for model_name, info in st.session_state["best_params"].items():
                rows.append(
                    {
                        "Modèle": model_name,
                        f"Score CV ({cv_metric})": info["score"],
                        "Paramètres": json.dumps(
                            info["params"],
                            ensure_ascii=False,
                            default=str,
                        ),
                    }
                )

            best_df = pd.DataFrame(rows)
            st.dataframe(best_df, use_container_width=True, hide_index=True)

            run_optimized = st.button(
                "🚀 Lancer les prévisions avec les paramètres optimaux",
                type="primary",
                use_container_width=True,
            )

            if run_optimized:
                params_by_model = {}

                for model_name in MODEL_NAMES:
                    if model_name in st.session_state["best_params"]:
                        params_by_model[model_name] = st.session_state["best_params"][model_name]["params"]
                    else:
                        params_by_model[model_name] = DEFAULT_PARAMS[model_name]

                with st.spinner("Prévisions avec les meilleurs paramètres Optuna..."):
                    forecasts = run_forecasts_parallel(
                        train_df=model_df,
                        params_by_model=params_by_model,
                        horizon=HORIZON,
                    )

                st.session_state["forecasts"] = forecasts
                st.session_state["forecast_params"] = params_by_model
                st.session_state["forecast_mode"] = "Optuna"

                st.success("Prévisions générées avec les paramètres optimaux.")

# =============================================================================
# Section 3 : résultats, comparaison 2026 et évaluation
# =============================================================================

if "forecasts" in st.session_state and st.session_state["forecasts"]:
    forecasts = st.session_state["forecasts"]
    forecast_mode = st.session_state.get("forecast_mode", "Manuel")

    st.subheader("🎯 Résultats des prévisions 52 semaines – année 2026")

    if actual.sum() == 0:
        st.warning(
            "Aucune vente réelle 2026 détectée pour ce produit sur la fenêtre de 52 semaines. "
            "Les métriques seront calculées sur une série réelle nulle."
        )

    # -------------------------------------------------------------------------
    # Graphique comparatif
    # -------------------------------------------------------------------------

    st.plotly_chart(
        plot_forecasts_vs_actual(
            future_df=future_df,
            actual=actual,
            forecasts=forecasts,
            selected_product=selected_product,
        ),
        use_container_width=True,
    )

    # -------------------------------------------------------------------------
    # Tableau de comparaison semaine par semaine
    # -------------------------------------------------------------------------

    st.markdown("#### Comparaison semaine par semaine")

    comp_df = pd.DataFrame(
        {
            "Semaine": future_df["label"].values,
            "Réel 2026": actual,
        }
    )

    model_cols = []
    for model_name in MODEL_NAMES:
        if model_name in forecasts:
            comp_df[model_name] = forecasts[model_name]
            model_cols.append(model_name)

    total_row = {
        "Semaine": "TOTAL",
        "Réel 2026": float(np.sum(actual)),
    }

    for model_name in model_cols:
        total_row[model_name] = float(np.sum(comp_df[model_name]))

    comp_display = pd.concat(
        [comp_df, pd.DataFrame([total_row])],
        ignore_index=True,
    )

    numeric_cols = ["Réel 2026"] + model_cols
    fmt = {c: "{:,.2f}" for c in numeric_cols}

    st.dataframe(
        comp_display.style.format(fmt, na_rep="N/A"),
        use_container_width=True,
        hide_index=True,
    )

    # -------------------------------------------------------------------------
    # Métriques de performance
    # -------------------------------------------------------------------------

    st.markdown("#### Métriques de performance sur 2026")

    metric_rows = []

    for model_name in MODEL_NAMES:
        if model_name not in forecasts:
            continue

        pred = forecasts[model_name]
        metrics = compute_performance_metrics(actual, pred)

        row = {"Modèle": model_name}
        row.update(metrics)

        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)

    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(
            by=["sMAPE (%)", "RMSE"],
            ascending=[True, True],
            na_position="last",
        ).reset_index(drop=True)

        best_model = metrics_df.iloc[0]["Modèle"]

        st.success(
            f"Meilleur modèle selon le sMAPE : **{best_model}** "
            f"(mode : {forecast_mode})."
        )

        metric_fmt = {
            "MAE": "{:,.3f}",
            "RMSE": "{:,.3f}",
            "MAPE (%)": "{:,.2f}",
            "sMAPE (%)": "{:,.2f}",
            "WAPE (%)": "{:,.2f}",
            "Bias": "{:,.3f}",
            "Moyenne prédite": "{:,.2f}",
            "Écart-type prédit": "{:,.3f}",
            "Min prédit": "{:,.2f}",
            "Max prédit": "{:,.2f}",
            "% zéros prédits": "{:,.2f}",
        }

        st.dataframe(
            metrics_df.style.format(metric_fmt, na_rep="N/A"),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("Aucun modèle disponible pour l'évaluation.")

else:
    st.info(
        "Lancez les prévisions depuis le mode manuel ou le mode Optuna "
        "pour afficher les résultats sur 52 semaines."
    )
