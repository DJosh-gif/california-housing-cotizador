import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Cotizador California Housing", page_icon="🏠", layout="wide")

# ── CSS personalizado ────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; text-align: center; color: #1a1a2e; margin-bottom: 0; }
    .sub-header  { font-size: 1rem; color: #6c757d; text-align: center; margin-top: 0; margin-bottom: 1.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px; padding: 1.2rem; color: white; text-align: center;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
    }
    .metric-card h3 { margin: 0; font-size: 0.85rem; opacity: 0.85; }
    .metric-card p  { margin: 0; font-size: 1.6rem; font-weight: 700; }
    .prediction-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 16px; padding: 2rem; text-align: center; color: white;
        box-shadow: 0 6px 20px rgba(17,153,142,0.4);
    }
    .prediction-box h2 { margin: 0; font-size: 1rem; opacity: 0.9; }
    .prediction-box p  { margin: 0.3rem 0 0 0; font-size: 2.4rem; font-weight: 800; }
    .section-divider { border-top: 2px solid #f0f2f6; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Cargar dataset local (Kaggle) ────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "housing.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df_raw = load_data()

# ── Feature engineering y modelo ─────────────────────────────────────────────
df = df_raw.dropna().copy()
df["rooms_per_household"]       = df["total_rooms"] / df["households"]
df["population_per_household"]  = df["population"] / df["households"]
df["bedrooms_per_room"]         = df["total_bedrooms"] / df["total_rooms"]

ALL_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity", "rooms_per_household", "population_per_household",
    "bedrooms_per_room",
]

@st.cache_data
def build_model():
    X = df[ALL_FEATURES].copy()
    y = df["median_house_value"]
    X = pd.get_dummies(X, columns=["ocean_proximity"], drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "R2":   r2_score(y_test, y_pred),
        "MAE":  mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
    }

    importances = pd.Series(np.abs(model.coef_), index=X.columns)
    importances = (importances / importances.max()).sort_values(ascending=False)

    return model, metrics, importances, X.columns.tolist()

model, metrics, importances, model_features = build_model()

OCEAN_OPTIONS = sorted(df_raw["ocean_proximity"].dropna().unique().tolist())

# ── UI ───────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🏠 Cotizador de Viviendas - California</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Cotiza el valor de una vivienda con Regresion Lineal Multiple | Dataset Kaggle (20,640 registros)</p>', unsafe_allow_html=True)

tab_cotizar, tab_datos, tab_modelo = st.tabs(["💰  Cotizar Vivienda", "📊  Dataset", "📈  Modelo"])

# ────────────────────────── COTIZAR ──────────────────────────────────────────
with tab_cotizar:
    st.subheader("Ajusta las caracteristicas y obtiene la cotizacion")

    with st.sidebar:
        st.header("🏡 Departamento a cotizar")

        st.markdown("**Ubicacion**")
        longitude        = st.slider("Longitud", -124.35, -114.31, -119.57, step=0.01)
        latitude         = st.slider("Latitud", 32.54, 41.95, 35.63, step=0.01)
        ocean_proximity  = st.selectbox("Proximidad al oceano", OCEAN_OPTIONS)

        st.markdown("---")
        st.markdown("**Departamento**")
        apt_rooms        = st.slider("Habitaciones", 1, 10, 3, step=1)
        apt_bedrooms     = st.slider("Dormitorios", 1, 5, 2, step=1)
        apt_area_m2      = st.slider("Superficie (m2)", 30, 200, 75, step=5)
        housing_median_age = st.slider("Antiguedad del edificio (anos)", 1.0, 52.0, 15.0, step=1.0)

        st.markdown("---")
        st.markdown("**Ingresos**")
        median_income = st.slider("Ingreso mensual del hogar (USD)", 1000, 25000, 5500, step=500)

        st.markdown("---")
        st.markdown("**Zona / Barrio**")
        households_in_block = st.slider("Viviendas en el bloque", 20, 1500, 500, step=10)

        st.info(
            "Los datos del modelo son a nivel de bloque. "
            "Se estiman automaticamente a partir de los datos del departamento."
        )
        predict_btn = st.button("🔍  Cotizar vivienda", type="primary", use_container_width=True)

    if predict_btn:
        people_per_apt = 2.5
        total_rooms        = apt_rooms * households_in_block
        total_bedrooms     = apt_bedrooms * households_in_block
        population         = int(people_per_apt * households_in_block)
        households         = households_in_block

        income_x10k = median_income / 10000.0

        rooms_per_household      = apt_rooms / people_per_apt
        population_per_household = people_per_apt
        bedrooms_per_room        = apt_bedrooms / max(apt_rooms, 1)

        input_data = pd.DataFrame([{
            "longitude":                  longitude,
            "latitude":                   latitude,
            "housing_median_age":         housing_median_age,
            "total_rooms":                total_rooms,
            "total_bedrooms":             total_bedrooms,
            "population":                 population,
            "households":                 households,
            "median_income":              income_x10k,
            "rooms_per_household":        rooms_per_household,
            "population_per_household":   population_per_household,
            "bedrooms_per_room":          bedrooms_per_room,
            "ocean_proximity":            ocean_proximity,
        }])

        input_data = pd.get_dummies(input_data, columns=["ocean_proximity"], drop_first=True)
        for col in model_features:
            if col not in input_data.columns:
                input_data[col] = 0
        input_data = input_data[model_features]

        prediction = model.predict(input_data)[0]

        st.markdown(
            f'<div class="prediction-box">'
            f'  <h2>Valor mediano estimado de la vivienda</h2>'
            f'  <p>${prediction:,.2f}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # Comparacion con promedios
        avg_vals = [df_raw[df_raw["ocean_proximity"] == o]["median_house_value"].mean() for o in OCEAN_OPTIONS]
        comp_df = pd.DataFrame({
            "Ubicacion": ["Tu prediccion"] + [f"Prom. {o}" for o in OCEAN_OPTIONS],
            "Valor":     [prediction] + avg_vals,
        })
        st.markdown("**Comparacion con promedios por zona**")
        st.bar_chart(comp_df.set_index("Ubicacion"), use_container_width=True)

        # Resumen de entrada
        with st.expander("Ver resumen de la cotizacion", expanded=False):
            input_display = pd.DataFrame({
                "Variable": [
                    "Longitud", "Latitud", "Prox. oceano",
                    "Antiguedad edificio (anos)", "Habitaciones depto", "Dormitorios depto",
                    "Superficie (m2)", "Ingreso mensual (USD)",
                    "Hab/hogar", "Pob/hogar", "Dorm/hab",
                    "Viviendas en el bloque",
                ],
                "Valor": [
                    longitude, latitude, ocean_proximity,
                    housing_median_age, apt_rooms, apt_bedrooms,
                    apt_area_m2, f"${median_income:,}",
                    f"{rooms_per_household:.1f}", f"{population_per_household:.1f}",
                    f"{bedrooms_per_room:.2f}", households_in_block,
                ],
            })
            st.dataframe(input_display, use_container_width=True, hide_index=True)

# ────────────────────────── DATOS ────────────────────────────────────────────
with tab_datos:
    st.subheader("California Housing Dataset (Kaggle)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registros", f"{len(df_raw):,}")
    c2.metric("Variables", len(df_raw.columns))
    c3.metric("Valor promedio", f"${df_raw['median_house_value'].mean():,.0f}")
    c4.metric("Sin nulos", f"{len(df):,}")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Primeras 20 filas**")
        st.dataframe(df_raw.head(20), use_container_width=True, hide_index=True)
    with col_b:
        st.markdown("**Estadisticas descriptivas**")
        st.dataframe(df_raw.describe().round(2), use_container_width=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.subheader("Distribuciones")

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("**Viviendas por zona (Ocean Proximity)**")
        st.bar_chart(df_raw["ocean_proximity"].value_counts(), use_container_width=True)
    with col_chart2:
        st.markdown("**Distribucion de Median Income**")
        st.bar_chart(df_raw["median_income"].value_counts().sort_index(), use_container_width=True)

# ────────────────────────── MODELO ───────────────────────────────────────────
with tab_modelo:
    st.subheader("Regresion Lineal Multiple - Metricas")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric-card"><h3>R2 Score</h3><p>{metrics["R2"]:.4f}</p></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric-card"><h3>MAE</h3><p>${metrics["MAE"]:,.0f}</p></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card"><h3>RMSE</h3><p>${metrics["RMSE"]:,.0f}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    col_f1, col_f2 = st.columns([3, 2])
    with col_f1:
        st.markdown("**Importancia de variables (normalizada)**")
        imp_df = importances.reset_index()
        imp_df.columns = ["Feature", "Importance"]
        st.bar_chart(imp_df.set_index("Feature"), use_container_width=True)
    with col_f2:
        st.markdown("**Coeficientes del modelo**")
        coef_df = pd.DataFrame({
            "Variable":    model_features,
            "Coeficiente": np.round(model.coef_, 2),
        }).sort_values("Coeficiente", key=abs, ascending=False)
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.caption(f"**Intercepto:** {model.intercept_:,.2f}")
