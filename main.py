import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Análise do Beta do Movimento", layout="wide")

st.title("Análise do β da Lei da Potência")
st.write("Cálculo do expoente β a partir de coordenadas X, Y e tempo.")

uploaded_file = st.file_uploader("Importe o arquivo CSV", type=["csv", "txt"])

def moving_average(signal, window=9):
    return (
        pd.Series(signal)
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .values
    )

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Pré-visualização dos dados")
    st.dataframe(df.head())

    colunas = df.columns.tolist()

    col1, col2, col3 = st.columns(3)

    with col1:
        time_col = st.selectbox("Coluna do tempo", colunas, index=0)

    with col2:
        x_col = st.selectbox("Coluna X", colunas, index=1)

    with col3:
        y_col = st.selectbox("Coluna Y", colunas, index=2)

    st.sidebar.header("Parâmetros da análise")

    tempo_em_ms = st.sidebar.checkbox("Tempo está em milissegundos", value=True)

    fs = st.sidebar.number_input(
        "Frequência de interpolação (Hz)",
        min_value=20,
        max_value=500,
        value=100,
        step=10
    )

    janela_suavizacao = st.sidebar.slider(
        "Janela da média móvel",
        min_value=3,
        max_value=51,
        value=9,
        step=2
    )

    percentil_vel = st.sidebar.slider(
        "Excluir velocidades abaixo do percentil",
        min_value=0,
        max_value=40,
        value=10,
        step=1
    )

    percentil_curv = st.sidebar.slider(
        "Excluir curvaturas abaixo do percentil",
        min_value=0,
        max_value=40,
        value=10,
        step=1
    )

    analisar = st.button("Calcular β")

    if analisar:

        tempo = df[time_col].astype(float).values
        x = df[x_col].astype(float).values
        y = df[y_col].astype(float).values

        if tempo_em_ms:
            tempo = tempo / 1000

        tempo = tempo - tempo[0]

        ordem = np.argsort(tempo)
        tempo = tempo[ordem]
        x = x[ordem]
        y = y[ordem]

        t_uniforme = np.arange(tempo[0], tempo[-1], 1 / fs)

        x_interp = np.interp(t_uniforme, tempo, x)
        y_interp = np.interp(t_uniforme, tempo, y)

        x_suave = moving_average(x_interp, janela_suavizacao)
        y_suave = moving_average(y_interp, janela_suavizacao)

        dt = 1 / fs

        dx = np.gradient(x_suave, dt)
        dy = np.gradient(y_suave, dt)

        ddx = np.gradient(dx, dt)
        ddy = np.gradient(dy, dt)

        velocidade = np.sqrt(dx**2 + dy**2)

        numerador = np.abs(dx * ddy - dy * ddx)
        denominador = (dx**2 + dy**2)**1.5

        curvatura = numerador / denominador

        velocidade[~np.isfinite(velocidade)] = np.nan
        curvatura[~np.isfinite(curvatura)] = np.nan

        mask = (
            np.isfinite(velocidade) &
            np.isfinite(curvatura) &
            (velocidade > np.nanpercentile(velocidade, percentil_vel)) &
            (curvatura > np.nanpercentile(curvatura, percentil_curv))
        )

        v_valid = velocidade[mask]
        k_valid = curvatura[mask]

        if len(v_valid) < 10:
            st.error("Poucos pontos válidos para estimar o β.")
        else:
            log_k = np.log(k_valid).reshape(-1, 1)
            log_v = np.log(v_valid)

            modelo = LinearRegression()
            modelo.fit(log_k, log_v)

            slope = modelo.coef_[0]
            intercept = modelo.intercept_
            r2 = modelo.score(log_k, log_v)
            beta = -slope

            st.subheader("Resultados")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("β estimado", f"{beta:.3f}")
            c2.metric("Inclinação", f"{slope:.3f}")
            c3.metric("Intercepto", f"{intercept:.3f}")
            c4.metric("R²", f"{r2:.3f}")

            if beta < 0.4:
                st.warning("β baixo: o movimento parece pouco aderente à lei da potência clássica.")
            elif beta < 0.55:
                st.info("β intermediário: há algum acoplamento entre velocidade e curvatura.")
            else:
                st.success("β próximo do valor clássico esperado para movimentos humanos naturais.")

            col_a, col_b = st.columns(2)

            with col_a:
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.plot(x_suave, y_suave)
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.set_title("Trajetória do movimento")
                ax.axis("equal")
                ax.invert_yaxis()
                st.pyplot(fig)

            with col_b:
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.scatter(log_k, log_v, alpha=0.5)

                x_linha = np.linspace(log_k.min(), log_k.max(), 100).reshape(-1, 1)
                y_linha = modelo.predict(x_linha)

                ax.plot(x_linha, y_linha)
                ax.set_xlabel("log(curvatura)")
                ax.set_ylabel("log(velocidade)")
                ax.set_title(f"Regressão log-log | β = {beta:.3f}; R² = {r2:.3f}")
                st.pyplot(fig)

            col_c, col_d = st.columns(2)

            with col_c:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot(t_uniforme, velocidade)
                ax.set_xlabel("Tempo (s)")
                ax.set_ylabel("Velocidade")
                ax.set_title("Velocidade tangencial")
                st.pyplot(fig)

            with col_d:
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.plot(t_uniforme, curvatura)
                ax.set_xlabel("Tempo (s)")
                ax.set_ylabel("Curvatura")
                ax.set_title("Curvatura")
                st.pyplot(fig)

            resultado = pd.DataFrame({
                "tempo_s": t_uniforme,
                "x_suave": x_suave,
                "y_suave": y_suave,
                "velocidade": velocidade,
                "curvatura": curvatura,
                "ponto_valido": mask
            })

            csv = resultado.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Baixar resultados em CSV",
                csv,
                "resultado_beta_movimento.csv",
                "text/csv"
            )

else:
    st.info("Importe um arquivo CSV com as colunas de tempo, X e Y.")
