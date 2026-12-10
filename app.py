"""Streamlit UI: chat with the forecasting assistant and see the forecast chart.

Run:  streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

import forecaster
from assistant import ForecastAssistant

st.set_page_config(page_title="Forecast Assistant", page_icon="📈", layout="wide")
st.title("📈 Forecast Assistant")
st.caption("Azure OpenAI for conversation · Amazon Chronos-Bolt for the numbers")


def get_assistant() -> ForecastAssistant:
    if "assistant" not in st.session_state:
        st.session_state.assistant = ForecastAssistant()
    return st.session_state.assistant


assistant = get_assistant()

with st.sidebar:
    st.header("Datasets")
    for name in assistant.datasets:
        st.write(f"• `{name}`")
    upload = st.file_uploader("Add your own CSV (date, value)", type="csv")
    if upload is not None:
        name = Path(upload.name).stem.replace(" ", "_").replace("-", "_").lower()
        tmp = Path(tempfile.gettempdir()) / f"forecast_upload_{name}.csv"
        tmp.write_bytes(upload.getvalue())
        try:
            forecaster.load_series(tmp)
            assistant.datasets[name] = tmp
            st.success(f"Added `{name}`")
        except Exception as ex:
            st.error(f"Couldn't read that CSV: {ex}")
    if st.button("New conversation"):
        del st.session_state["assistant"]
        st.rerun()

chat_col, chart_col = st.columns([1, 1])

with chat_col:
    for m in assistant.messages:
        if m["role"] in {"user", "assistant"} and m.get("content"):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    if prompt := st.chat_input("e.g. Forecast airline passengers for the next 12 months"):
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            st.markdown(assistant.ask(prompt))
        st.rerun()

with chart_col:
    fc = assistant.last_forecast
    if fc is None:
        st.info("Ask for a forecast and the chart will appear here.")
    else:
        hist = fc.history.iloc[-max(4 * len(fc.table), 48):]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(hist.index, hist.values, label="History", color="#4a5568")
        ax.plot(fc.table.index, fc.table["median"], label="Forecast (median)", color="#2b6cb0")
        ax.fill_between(
            fc.table.index, fc.table["low"], fc.table["high"],
            alpha=0.25, color="#2b6cb0", label="80% interval",
        )
        ax.set_title(f"{assistant.last_dataset} - {len(fc.table)}-step forecast")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        st.dataframe(fc.table.round(2), use_container_width=True)
