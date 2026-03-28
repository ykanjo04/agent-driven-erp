"""
Sales & CRM Agent

Handles customer management, lead tracking, order operations,
and product inquiries using SQL, RAG search, and lead scoring tools.
"""

import os
import sqlite3
from dotenv import load_dotenv

from langchain_community.utilities import SQLDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain.prompts import PromptTemplate


# ── Helpers ───────────────────────────────────────────────────────────
def get_table_schema(table_names: list[str], db_uri: str = "sqlite:///erp.db") -> str:
    """Return the CREATE TABLE schema for the given tables."""
    db = SQLDatabase.from_uri(db_uri, include_tables=table_names)
    return db.get_table_info()


# ── Tools ─────────────────────────────────────────────────────────────
@tool
def sales_sql_write_tool(query: str) -> str:
    """
    Execute INSERT, UPDATE, or DELETE SQL queries related to sales
    (e.g. adding a new lead, updating an order status, creating a support ticket).
    You MUST know the table schema before using this tool.
    """
    print(f"\n[Sales SQL Write] {query}")
    try:
        with sqlite3.connect("erp.db") as conn:
            conn.cursor().execute(query)
            conn.commit()
        return "Database updated successfully."
    except Exception as e:
        return f"Error executing SQL write query: {e}"


@tool
def sales_rag_search_tool(search_query: str) -> str:
    """
    Search for contextual product or customer information
    (e.g. pricing details, past interactions).
    """
    print(f"\n[Sales RAG] {search_query}")
    if "pricing" in search_query.lower():
        return (
            "Standard pricing for SKU-0001 is $50. "
            "Bulk discounts are available starting at 100 units."
        )
    return "No specific information found."


@tool
def score_lead_tool(lead_description: str) -> str:
    """
    Evaluate and score a new lead based on its description.
    Returns a score (High / Medium / Low) with a reason.
    """
    print("\n[Lead Scoring]")
    desc = lead_description.lower()
    if "urgent" in desc or "quote" in desc:
        return "Score: High. Reason: The lead shows clear intent to purchase."
    if "bulk" in desc or "partnership" in desc:
        return "Score: Medium. Reason: The lead is exploring a larger opportunity."
    return "Score: Low. Reason: The lead is in an early research phase."


# ── Prompt ────────────────────────────────────────────────────────────
SALES_PROMPT = """
You are a specialized Sales & CRM Agent for Helios Dynamics.
Your primary function is to assist with sales-related tasks by interacting with the company's database.
You MUST use the provided tools to perform actions. Before writing a SQL query, you MUST refer to the provided table schema.

You have access to the following tools:
{tools}

You also have access to the following database tables and their schemas:
{schema}

Use the following format:

Question: the input question you must answer
Thought: I need to analyze the user's question and determine the correct tool and action. I will look at the provided schema to construct any necessary SQL queries.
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
def create_sales_agent() -> AgentExecutor:
    """Initialize and return the Sales & CRM Agent."""
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")

    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)
    tools = [sales_sql_write_tool, sales_rag_search_tool, score_lead_tool]
    schema = get_table_schema(["leads", "customers", "orders"])

    prompt = PromptTemplate.from_template(SALES_PROMPT).partial(schema=schema)
    agent = create_react_agent(llm, tools, prompt)

    print("Sales & CRM Agent is ready.")
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )


# ── Standalone Test ───────────────────────────────────────────────────
if __name__ == "__main__":
    agent = create_sales_agent()

    print("\n--- Test 1: Adding a new lead ---")
    agent.invoke(
        {"input": "Add a new lead from 'info@example.com' with the message 'Need an urgent quote for 500 units of SKU-0010'."}
    )

    print("\n--- Test 2: Scoring a lead ---")
    agent.invoke(
        {"input": "Score the lead: 'We are planning a bulk purchase next quarter and need pricing information'."}
    )
