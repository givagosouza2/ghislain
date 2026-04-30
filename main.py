# app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.stats import linregress

st.set_page_config(layout="wide")

st.title("Análise de Movimento: duração, velocidade e covariação velocidade-curvatura")

st.markdown("""
Este aplicativo calcula métricas cinemáticas a partir de coordenadas espaciais 2D:

- Movement duration
- Velocidade média
- Velocidade máxima
- Curvatura
- Raio de curvatura
- Relação velocidade-curvatura
- Expoente β da power law
""")

uploaded_file = st.file_uploader("Carregue um arquivo CSV ou TXT com colunas de tempo, x e y", type=["csv", "txt"])

if uploaded_file is not None:

    sep = st.selectbox("Separador do arquivo", ["Automático", ",", ";", "\t", "espaço"])

    if sep == "Automático":
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
    elif sep == "espaço":
        df = pd.read_csv(uploaded_file, sep=r"\s+", engine="python")
    else:
        df = pd.read_csv(uploaded_file, sep=sep)

    st.subheader("Pré-visualização dos dados")
    st.dataframe(df.head())

    cols = df.columns.tolist()

    col_t = st.selectbox("Coluna do tempo", cols)
    col_x = st.selectbox("Coluna X", cols)
    col_y = st.selectbox("Coluna Y", cols)

    t = df[col_t].to_numpy(dtype=float)
    x = df[col_x].to_numpy(dtype=float)
    y = df[col_y].to_numpy(dtype=float)

    # Remove NaN
    mask = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    t = t[mask]
    x = x[mask]
    y = y[mask]

    # Ordena pelo tempo
    order = np.argsort(t)
    t = t[order]
    x = x[order]
    y = y[order]

    t = t / 1000.0

    st.sidebar.header("Configurações")

    usar_filtro = st.sidebar.checkbox("Aplicar filtro passa-baixa", value=True)
    cutoff = st.sidebar.number_input("Frequência de corte do filtro (Hz)", value=5.0, min_value=0.01)
    ordem = st.sidebar.number_input("Ordem do filtro Butterworth", value=4, min_value=1, max_value=8)

    # Frequência de amostragem estimada
    dt = np.median(np.diff(t))
    fs = 1 / dt

    st.sidebar.write(f"Frequência estimada: {fs:.2f} Hz")

    if usar_filtro:
        nyq = fs / 2
        if cutoff < nyq:
            b, a = butter(ordem, cutoff / nyq, btype="low")
            x_f = filtfilt(b, a, x)
            y_f = filtfilt(b, a, y)
        else:
            st.warning("A frequência de corte deve ser menor que a frequência de Nyquist.")
            x_f, y_f = x, y
    else:
        x_f, y_f = x, y

    # Derivadas
    dx = np.gradient(x_f, t)
    dy = np.gradient(y_f, t)

    ddx = np.gradient(dx, t)
    ddy = np.gradient(dy, t)

    # Velocidade tangencial
    velocity = np.sqrt(dx**2 + dy**2)

    # Aceleração
    acceleration = np.sqrt(ddx**2 + ddy**2)

    # Curvatura: kappa = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
    numerator = np.abs(dx * ddy - dy * ddx)
    denominator = (dx**2 + dy**2)**1.5

    curvature = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 1e-12
    )

    radius = 1 / curvature

    # Remove valores ruins para regressão
    valid = (
        np.isfinite(velocity) &
        np.isfinite(curvature) &
        (velocity > 0) &
        (curvature > 0)
    )

    log_v = np.log(velocity[valid])
    log_c = np.log(curvature[valid])

    slope, intercept, r_value, p_value, std_err = linregress(log_c, log_v)

    # Convenção:
    # log(V) = log(K) + slope * log(curvature)
    #
    # Para a power law clássica:
    # V ~ curvature^(-1/3)
    #
    # Assim, slope esperado ≈ -1/3.
    beta_from_tangential_velocity = -slope

    movement_duration = t[-1] - t[0]
    mean_velocity = np.nanmean(velocity)
    max_velocity = np.nanmax(velocity)
    time_max_velocity = t[np.nanargmax(velocity)]

    path_length = np.trapezoid(velocity, t)

    results = pd.DataFrame({
        "Métrica": [
            "Movement duration",
            "Path length",
            "Mean velocity",
            "Maximum velocity",
            "Time of maximum velocity",
            "Mean curvature",
            "Median curvature",
            "Mean radius of curvature",
            "Slope log(V) vs log(curvature)",
            "Beta estimado",
            "R² da relação log-log",
            "p-valor da regressão"
        ],
        "Valor": [
            movement_duration,
            path_length,
            mean_velocity,
            max_velocity,
            time_max_velocity,
            np.nanmean(curvature),
            np.nanmedian(curvature),
            np.nanmean(radius[np.isfinite(radius)]),
            slope,
            beta_from_tangential_velocity,
            r_value**2,
            p_value
        ]
    })

    st.subheader("Resultados")
    st.dataframe(results)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        sc = ax.scatter(x_f, y_f, c=velocity, s=10)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title("Trajetória colorida pela velocidade")
        plt.colorbar(sc, ax=ax, label="Velocidade")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        ax.plot(t, velocity)
        ax.axvline(time_max_velocity, linestyle="--")
        ax.set_xlabel("Tempo")
        ax.set_ylabel("Velocidade")
        ax.set_title("Velocidade tangencial")
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots()
        ax.plot(t, curvature)
        ax.set_xlabel("Tempo")
        ax.set_ylabel("Curvatura")
        ax.set_title("Curvatura ao longo do tempo")
        st.pyplot(fig)

    with col4:
        fig, ax = plt.subplots()
        ax.scatter(log_c, log_v, s=10)

        x_line = np.linspace(np.min(log_c), np.max(log_c), 100)
        y_line = intercept + slope * x_line

        ax.plot(x_line, y_line)
        ax.set_xlabel("log(curvatura)")
        ax.set_ylabel("log(velocidade)")
        ax.set_title(f"Speed-curvature covariation | slope={slope:.3f}, beta={beta_from_tangential_velocity:.3f}")
        st.pyplot(fig)

    st.subheader("Exportar resultados")

    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Baixar resultados em CSV",
        data=csv,
        file_name="movement_analysis_results.csv",
        mime="text/csv"
    )
