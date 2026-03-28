"""
Router Agent — Central Query Classifier & Dispatcher

Classifies each user query into a domain (Sales, Finance, Inventory,
Analytics, or Greeting) using an LLM, then routes it to the
corresponding specialized agent for execution.
"""

import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

from sales_agent import create_sales_agent
from finance_agent import create_finance_agent
from inventory_agent import create_inventory_agent
from analytics_agent import create_analytics_agent

# ── Session Memory Store ──────────────────────────────────────────────
_store: dict[str, ChatMessageHistory] = {}


def _get_session_history(session_id: str) -> ChatMessageHistory:
    """Return (or create) the chat history for a given session."""
    if session_id not in _store:
        _store[session_id] = ChatMessageHistory()
    return _store[session_id]


# ── Router Factory ────────────────────────────────────────────────────
def create_router_agent():
    """
    Build and return the memory-enabled Router Chain.

    Pipeline:
        1. Classify the user query into a topic.
        2. Route to the matching specialized agent.
        3. Wrap with per-session message history.
    """
    print("Initializing Router Agent...")
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")

    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)

    # Initialize specialized agents
    sales_agent = create_sales_agent()
    finance_agent = create_finance_agent()
    inventory_agent = create_inventory_agent()
    analytics_agent = create_analytics_agent()

    # ── Step 1: Topic Classification ─────────────────────────────────
    classification_prompt = PromptTemplate(
        template=(
            "Your task is to classify the user's question into one of the "
            "following categories based on its content.\n"
            "Do not answer the question. Only output the category name.\n\n"
            "Categories: [SALES, FINANCE, INVENTORY, ANALYTICS, GREETING]\n\n"
            "User Question:\n{input}\n\n"
            "Classification:"
        ),
        input_variables=["input"],
    )
    topic_chain = classification_prompt | llm | StrOutputParser()

    # ── Step 2: Domain-Specific Chains ───────────────────────────────
    sales_chain = RunnableLambda(lambda x: sales_agent.invoke(x["input"])["output"])
    finance_chain = RunnableLambda(lambda x: finance_agent.invoke(x["input"])["output"])
    inventory_chain = RunnableLambda(lambda x: inventory_agent.invoke(x["input"])["output"])
    analytics_chain = RunnableLambda(lambda x: analytics_agent.invoke(x["input"])["output"])
    greeting_chain = RunnableLambda(
        lambda x: "Hello! I am the Helios Dynamics ERP assistant. How can I help you today?"
    )
    fallback_chain = RunnableLambda(
        lambda x: (
            "I'm sorry, I'm not sure how to handle that. "
            "I can assist with Sales, Finance, Inventory, and Analytics inquiries."
        )
    )

    # ── Step 3: Branch Router ────────────────────────────────────────
    router_branch = RunnableBranch(
        (lambda x: "SALES" in x["topic"], sales_chain),
        (lambda x: "FINANCE" in x["topic"], finance_chain),
        (lambda x: "INVENTORY" in x["topic"], inventory_chain),
        (lambda x: "ANALYTICS" in x["topic"], analytics_chain),
        (lambda x: "GREETING" in x["topic"], greeting_chain),
        fallback_chain,
    )

    # ── Step 4: Full Pipeline ────────────────────────────────────────
    full_chain = (
        {"topic": topic_chain, "input": lambda x: x}
        | router_branch
    )

    # ── Step 5: Wrap with Conversation Memory ────────────────────────
    agent_with_history = RunnableWithMessageHistory(
        full_chain,
        _get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    print("Router Agent is ready.")
    return agent_with_history
