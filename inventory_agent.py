"""
Inventory & Supply Chain Agent

Manages stock levels, supplier information, and purchase orders.
Includes a demand forecasting tool for inventory planning.
"""

import os
import sqlite3
import random
import json
from dotenv import load_dotenv

from langchain_community.utilities import SQLDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain.prompts import PromptTemplate

from sales_agent import get_table_schema


# ── Tools ─────────────────────────────────────────────────────────────
@tool
def inventory_sql_tool(query: str) -> str:
    """
    Execute SELECT, INSERT, or UPDATE SQL queries on inventory data
    (stock levels, product details, purchase orders).
    You MUST know the table schema before using this tool.
    """
    print(f"\n[Inventory SQL] {query}")
    clean = query.strip().replace("```sql", "").replace("```", "").strip()

    db = SQLDatabase.from_uri("sqlite:///erp.db")
    try:
        if clean.upper().startswith("SELECT"):
            return db.run(clean)
        with sqlite3.connect("erp.db") as conn:
            conn.cursor().execute(clean)
            conn.commit()
        return "Database updated successfully."
    except Exception as e:
        return f"Error executing SQL query: {e}"


@tool
def forecast_tool(input_data: str) -> str:
    """
    Forecast future demand for a product.
    Input MUST be a JSON string: {"product_id": <int>, "days_to_forecast": <int>}
    """
    print(f"\n[Forecast] {input_data}")
    try:
        data = json.loads(input_data)
        pid = int(data["product_id"])
        days = int(data["days_to_forecast"])

        base = pid % 10 + 5
        seasonality = 1 + (days / 90)
        noise = random.uniform(0.9, 1.1)
        units = int(base * days * seasonality * noise)

        return (
            f"Forecast for Product ID {pid} over the next {days} days: "
            f"approximately {units} units will be needed."
        )
    except json.JSONDecodeError:
        return "Error: Input must be a valid JSON string."
    except KeyError as e:
        return f"Error: Missing required key in JSON input: {e}"
    except Exception as e:
        return f"An error occurred during forecasting: {e}"


# ── Prompt ────────────────────────────────────────────────────────────
INVENTORY_PROMPT = """
You are a specialized Inventory and Supply Chain Agent for Helios Dynamics.
Your purpose is to manage stock, suppliers, and purchase orders by interacting with the company's database.
You MUST use the provided tools to perform actions. Before writing a SQL query, you MUST refer to the provided table schema.

You have access to the following tools:
{tools}

You also have access to the following database tables and their schemas:
{schema}

Use the following format:

Question: the input question you must answer
Thought: I need to understand the user's request and select the correct tool. If it's a database operation, I'll use the schema to build the SQL query. For forecasting, I will construct a JSON string with the required keys.
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: I have the result and can now form the final answer for the user.
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}
"""


# ── Agent Factory ─────────────────────────────────────────────────────
def create_inventory_agent() -> AgentExecutor:
    """Initialize and return the Inventory & Supply Chain Agent."""
    load_dotenv()
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)
    tools = [inventory_sql_tool, forecast_tool]
    schema = get_table_schema(["products", "stock", "suppliers", "purchase_orders"])

    prompt = PromptTemplate.from_template(INVENTORY_PROMPT).partial(schema=schema)
    agent = create_react_agent(llm, tools, prompt)

    print("Inventory & Supply Chain Agent is ready.")
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )


# ── Standalone Test ───────────────────────────────────────────────────
if __name__ == "__main__":
    agent = create_inventory_agent()

    print("\n--- Test 1: Stock check ---")
    agent.invoke({"input": "How many units of 'SKU-0010' do we have in stock?"})

    print("\n--- Test 2: Demand forecast ---")
    agent.invoke({"input": "Forecast demand for product ID 15 for the next 90 days."})
