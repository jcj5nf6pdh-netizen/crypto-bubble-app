import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# =========================
# ESTILO
# =========================

st.set_page_config(page_title="Crypto Bubble Detector", layout="wide")

st.markdown("""
<style>
body {
    background-color: #0e1117;
}
h1, h2, h3 {
    color: #ffffff;
}
div.stButton > button {
    background-color: #ff4b4b;
    color: white;
    font-weight: bold;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================

st.markdown("""
# 📈 Detector de Burbujas en Criptomonedas
Análisis del riesgo de sobrevaloración en el mercado cripto mediante indicadores cuantitativos.
""")

st.divider()

# =========================
# CONFIGURACIÓN
# =========================

crypto_dict = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD"
}

col1, col2, col3 = st.columns(3)

with col1:
    crypto = st.selectbox("Criptomoneda", list(crypto_dict.keys()))

with col2:
    start_date = st.date_input("Fecha inicio", pd.to_datetime("2020-01-01"))

with col3:
    end_date = st.date_input("Fecha fin", pd.to_datetime("2023-01-01"))

window = st.slider("Periodo de cálculo (días)", 3, 30, 7)

st.divider()

# =========================
# BOTÓN
# =========================

if st.button("Analizar"):

    df = yf.download(crypto_dict[crypto], start=start_date, end=end_date)

    if df.empty:
        st.error("No hay datos disponibles para ese rango de fechas.")
    else:
        df = df[['Close', 'Volume']].dropna()

        df['Returns'] = df['Close'].pct_change()
        df['Volatility'] = df['Returns'].rolling(window).std()
        df['Momentum'] = df['Close'] / df['Close'].shift(window)
        df.dropna(inplace=True)

        if len(df) == 0:
            st.error("No hay suficientes datos para calcular el modelo.")
        else:
            scaler = MinMaxScaler()
            df['Bubble_Index'] = scaler.fit_transform(
                df[['Volatility', 'Momentum', 'Volume']]
            ).mean(axis=1)

            # =========================
            # RESULTADO
            # =========================

            st.markdown("## 🔍 Resultado del análisis")

            last = df['Bubble_Index'].iloc[-1]

            colA, colB, colC = st.columns(3)

            with colA:
                st.metric("Criptomoneda", crypto)

            with colB:
                st.metric("Riesgo actual", round(last, 3))

            with colC:
                if last > 0.7:
                    st.metric("Nivel", "ALTO 🔴")
                elif last > 0.4:
                    st.metric("Nivel", "MEDIO 🟡")
                else:
                    st.metric("Nivel", "BAJO 🟢")

            st.divider()

            # =========================
            # GRÁFICOS
            # =========================

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Precio")
                st.line_chart(df['Close'])

            with col2:
                st.subheader("Bubble Risk Index")
                st.line_chart(df['Bubble_Index'])

            st.divider()

            # =========================
            # INTERPRETACIÓN
            # =========================

            st.subheader("Interpretación")

            if last > 0.7:
                st.warning("Alta probabilidad de burbuja: volatilidad elevada y crecimiento acelerado.")
            elif last > 0.4:
                st.info("Crecimiento significativo con cierto riesgo.")
            else:
                st.success("Mercado estable sin señales de burbuja.")

            st.divider()

            # =========================
            # TABLA
            # =========================

            st.subheader("Datos recientes")
            st.dataframe(df[['Close', 'Volume', 'Bubble_Index']].tail(10))

            st.divider()

            # =========================
            # COMPARACIÓN
            # =========================

            st.subheader("Comparación de riesgo medio")

            risks = {}

            for name, ticker in crypto_dict.items():
                temp = yf.download(ticker, start=start_date, end=end_date)

                if temp.empty:
                    continue

                temp = temp[['Close', 'Volume']].dropna()

                temp['Returns'] = temp['Close'].pct_change()
                temp['Volatility'] = temp['Returns'].rolling(window).std()
                temp['Momentum'] = temp['Close'] / temp['Close'].shift(window)
                temp.dropna(inplace=True)

                if len(temp) == 0:
                    continue

                scaler = MinMaxScaler()
                temp['Bubble_Index'] = scaler.fit_transform(
                    temp[['Volatility', 'Momentum', 'Volume']]
                ).mean(axis=1)

                risks[name] = round(temp['Bubble_Index'].mean(), 3)

            if len(risks) == 0:
                st.warning("No hay suficientes datos para comparar.")
            else:
                df_risk = pd.DataFrame(list(risks.items()), columns=["Criptomoneda", "Riesgo medio"])
                st.dataframe(df_risk)

            st.divider()

            # =========================
            # DESCARGA
            # =========================

            csv = df.to_csv().encode('utf-8')
            st.download_button("📥 Descargar datos", csv, "datos_crypto.csv", "text/csv")

# =========================
# FOOTER
# =========================

st.markdown("---")
st.caption("Proyecto de análisis de burbujas en criptomonedas basado en datos históricos y modelos cuantitativos.")