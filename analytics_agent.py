"""
Analytics & Reporting Agent

Answers high-level business questions that require data aggregation,
reporting, or cross-table analysis. Uses a RAG-augmented NL-to-SQL
pipeline to generate queries, execute them, and return human-readable
summaries.
"""

import os
from dotenv import load_dotenv

from langchain_community.utilities import SQLDatabase
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain import hub

# ── Initialization ────────────────────────────────────────────────────
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found. Add it to your .env file.")

llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

db = SQLDatabase.from_uri(
    "sqlite:///erp.db",
    include_tables=[
        "customers", "leads", "products", "orders", "order_items",
        "invoices", "invoice_lines", "payments", "stock", "suppliers",
    ],
    sample_rows_in_table_info=3,
)

# ── RAG Glossary ──────────────────────────────────────────────────────
glossary_docs = [
    Document(page_content=(
        "Total Revenue: Calculate by summing the multiplication of "
        "quantity and price from the 'order_items' table."
    )),
    Document(page_content=(
        "Best-selling products: Determined by the highest total quantity "
        "sold from 'order_items'. Join with 'products' to get names."
    )),
    Document(page_content=(
        "Sales by Country: The database does NOT contain country information. "
        "If asked, state this information is unavailable."
    )),
]
vector_store = FAISS.from_documents(glossary_docs, embeddings)
rag_retriever = vector_store.as_retriever()


# ── NL-to-SQL-to-Answer Chain ─────────────────────────────────────────
def _clean_sql(sql: str) -> str:
    return sql.strip().replace("```sql", "").replace("```", "").strip()


def _run_sql(query: str) -> str:
    try:
        return db.run(query)
    except Exception as e:
        return f"Error executing SQL query: {e}. Query was: {query}"


sql_prompt = PromptTemplate.from_template(
    "Based on the schema, context, and question, write a SQL query. "
    "If the context states data is unavailable, generate a query that "
    "selects a message stating this.\n"
    "Schema: {schema}\nContext: {context}\nQuestion: {question}\nSQL Query:"
)

answer_prompt = PromptTemplate.from_template(
    "Based on the user's question and the SQL result, write a natural, "
    "human-readable answer.\n"
    "Question: {question}\nSQL Result: {result}\nFinal Answer:"
)

analytics_chain = (
    {
        "sql_query": RunnablePassthrough.assign(
            schema=lambda _: db.get_table_info(),
            context=lambda x: "\n".join(
                doc.page_content for doc in rag_retriever.invoke(x["question"])
            ),
        )
        | sql_prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(_clean_sql),
        "question": lambda x: x["question"],
    }
    | RunnablePassthrough.assign(result=lambda x: _run_sql(x["sql_query"]))
    | answer_prompt
    | llm
    | StrOutputParser()
)


# ── Tool Wrapper ──────────────────────────────────────────────────────
@tool
def comprehensive_analytics_tool(question: str) -> str:
    """
    Answer any quantitative business question. Performs a full analysis
    from natural language to a final, human-readable answer.
    """
    print(f"\n[Analytics] {question}")
    return analytics_chain.invoke({"question": question})


# ── Agent Factory ─────────────────────────────────────────────────────
def create_analytics_agent() -> AgentExecutor:
    """Initialize and return the Analytics & Reporting Agent."""
    tools = [comprehensive_analytics_tool]
    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, tools, prompt)

    print("Analytics & Reporting Agent is ready.")
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )


# ── Standalone Test ───────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists("erp.db"):
        print("Error: 'erp.db' not found. Please place the database file in this directory.")
    else:
        agent = create_analytics_agent()

        print("\n--- Test 1: Revenue query ---")
        r1 = agent.invoke({"input": "What is our total revenue?"})
        print("Answer:", r1["output"])

        print("\n--- Test 2: Unavailable data ---")
        r2 = agent.invoke({"input": "Show the top 5 countries by total sales"})
        print("Answer:", r2["output"])
