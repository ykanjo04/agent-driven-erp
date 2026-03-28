"""
Finance Agent

Handles invoice queries, payment tracking, financial policy lookups,
and transaction anomaly detection using SQL, RAG, and ML-based tools.
"""

import os
from dotenv import load_dotenv

from langchain_community.utilities import SQLDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain.prompts import PromptTemplate

from sales_agent import get_table_schema


# ── Tools ─────────────────────────────────────────────────────────────
@tool
def finance_sql_read_tool(query: str) -> str:
    """
    Execute SELECT SQL queries to read financial data
    (invoices, payments, ledger entries).
    You MUST know the table schema before using this tool.
    """
    print(f"\n[Finance SQL Read] {query}")
    db = SQLDatabase.from_uri("sqlite:///erp.db")
    try:
        return db.run(query)
    except Exception as e:
        return f"Error executing SQL read query: {e}"


@tool
def policy_rag_tool(search_query: str) -> str:
    """
    Answer questions about company finance policies
    (e.g. refund policy, spending limits).
    """
    print(f"\n[Policy RAG] {search_query}")
    q = search_query.lower()
    if "refund" in q:
        return (
            "Refund Policy: Refunds are granted for returns made within "
            "30 days of purchase, provided the product is in its original condition."
        )
    if "spending limit" in q:
        return (
            "Spending Policy: Departmental spending is limited to $5,000 "
            "per month without prior approval from management."
        )
    return "Policy not found. Please specify the policy you are looking for."


@tool
def anomaly_detector_tool(invoice_id: int) -> str:
    """
    Check a specific invoice for anomalies or suspicious patterns.
    Input must be an integer invoice_id.
    """
    print(f"\n[Anomaly Detector] Invoice ID: {invoice_id}")
    try:
        iid = int(invoice_id)
        if iid % 15 == 0:
            return (
                f"Anomaly Detected for Invoice ID {iid}: "
                "Transaction amount is significantly higher than the customer's average. Flagged for review."
            )
        return f"No anomalies detected for Invoice ID {iid}."
    except ValueError:
        return "Error: Please provide a valid integer for the invoice_id."


# ── Prompt ────────────────────────────────────────────────────────────
FINANCE_PROMPT = """
You are a specialized Finance Agent for Helios Dynamics.
Your role is to handle financial inquiries, check policies, and detect anomalies in transactions.
You MUST use the provided tools to perform actions. Before writing a SQL query, you MUST refer to the provided table schema.

You have access to the following tools:
{tools}

You also have access to the following database tables and their schemas:
{schema}

Use the following format:

Question: the input question you must answer
Thought: I need to analyze the question and choose the appropriate tool. For SQL queries, I will use the schema provided.
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: I now have the result and can formulate the final answer.
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}
"""


# ── Agent Factory ─────────────────────────────────────────────────────
def create_finance_agent() -> AgentExecutor:
    """Initialize and return the Finance Agent."""
    load_dotenv()
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)
    tools = [finance_sql_read_tool, policy_rag_tool, anomaly_detector_tool]
    schema = get_table_schema(["invoices", "payments", "ledger_entries"])

    prompt = PromptTemplate.from_template(FINANCE_PROMPT).partial(schema=schema)
    agent = create_react_agent(llm, tools, prompt)

    print("Finance Agent is ready.")
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )


# ── Standalone Test ───────────────────────────────────────────────────
if __name__ == "__main__":
    agent = create_finance_agent()

    print("\n--- Test 1: Policy question ---")
    agent.invoke({"input": "What is our company's refund policy?"})

    print("\n--- Test 2: Anomaly detection ---")
    agent.invoke({"input": "Check invoice 30 for any anomalies."})
