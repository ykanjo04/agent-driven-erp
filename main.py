"""
Helios Dynamics ERP Agent — FastAPI Backend Server

This module initializes the FastAPI application and exposes
the /chat endpoint that connects the Streamlit frontend to
the multi-agent Router Chain.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from router_agent import create_router_agent

# ── App Initialization ───────────────────────────────────────────────
app = FastAPI(
    title="Helios Dynamics ERP Agent API",
    description="API for interacting with the modular, agent-driven ERP system.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response Schemas ────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_session"

class ChatResponse(BaseModel):
    reply: str

# ── Agent Initialization ─────────────────────────────────────────────
agent_with_chat_history = create_router_agent()

# ── Endpoints ─────────────────────────────────────────────────────────
@app.get("/")
def read_root():
    """Health-check endpoint."""
    return {"status": "Helios Dynamics ERP Agent API is running."}

@app.post("/chat", response_model=ChatResponse)
def chat_with_agent(request: ChatRequest):
    """Handle a user message with session-specific conversation memory."""
    print(f"[session={request.session_id}] {request.message}")

    response = agent_with_chat_history.invoke(
        {"input": request.message},
        config={"configurable": {"session_id": request.session_id}},
    )

    final_reply = response if isinstance(response, str) else str(response)
    return ChatResponse(reply=final_reply)

# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
