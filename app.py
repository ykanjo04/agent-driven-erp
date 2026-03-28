"""
Helios Dynamics ERP Agent — Streamlit Frontend

A conversational chat interface that communicates with
the FastAPI backend to interact with the ERP system.
"""

import streamlit as st
import requests
import json

# ── Page Configuration ────────────────────────────────────────────────
st.set_page_config(
    page_title="Helios Dynamics ERP Chat",
    page_icon="🏢",
    layout="wide",
)

# ── Backend API URL ───────────────────────────────────────────────────
# Change this to your deployed URL when running in production
API_URL = "http://127.0.0.1:8000/chat"

# ── Session State ─────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome to Helios Dynamics! How can I help you with your ERP tasks today?",
        }
    ]

# ── UI ────────────────────────────────────────────────────────────────
st.title("Helios Dynamics ERP Chat Assistant 🏢")
st.caption("Your intelligent interface for Sales, Finance, Inventory, and Analytics.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── User Input Handling ───────────────────────────────────────────────
if prompt := st.chat_input("What would you like to do?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")

        try:
            payload = {"message": prompt}
            response = requests.post(
                API_URL,
                data=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()

            assistant_reply = response.json().get(
                "reply", "Sorry, I encountered an error."
            )
            placeholder.markdown(assistant_reply)
            st.session_state.messages.append(
                {"role": "assistant", "content": assistant_reply}
            )

        except requests.exceptions.RequestException as e:
            error_msg = (
                f"Could not connect to the backend. "
                f"Please ensure the FastAPI server is running.\n\n**Error:** {e}"
            )
            placeholder.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg}
            )
