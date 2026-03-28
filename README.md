# Agent-Driven ERP System

A modular, AI-powered ERP system built for **Helios Dynamics** that replaces traditional ERP workflows with a dynamic, natural-language chat interface. Users interact with core business processes — Sales, Finance, Inventory, and Analytics — through conversation, powered by LLM agents that understand intent and take action.

## Architecture

```
┌─────────────────┐       ┌─────────────────────┐       ┌──────────────────────┐
│   Streamlit UI  │──────▶│   FastAPI Backend    │──────▶│    Router Agent       │
│   (app.py)      │◀──────│   (main.py)          │◀──────│  (router_agent.py)   │
└─────────────────┘  HTTP └─────────────────────┘       └──────────┬───────────┘
                                                                   │ classifies
                                                                   │ & routes
                              ┌─────────────────────────────────────┼─────────────────────────────────────┐
                              │                    │                │                    │                 │
                        ┌─────▼─────┐       ┌──────▼──────┐  ┌─────▼──────┐     ┌───────▼───────┐        │
                        │   Sales   │       │  Finance    │  │ Inventory  │     │  Analytics    │   Greeting
                        │   Agent   │       │  Agent      │  │ Agent      │     │  Agent        │   (static)
                        └─────┬─────┘       └──────┬──────┘  └─────┬──────┘     └───────┬───────┘
                              │                    │               │                    │
                        ┌─────▼─────┐       ┌──────▼──────┐  ┌────▼───────┐     ┌──────▼────────┐
                        │ SQL Write │       │ SQL Read    │  │ SQL R/W    │     │ NL→SQL→Answer │
                        │ RAG Search│       │ Policy RAG  │  │ Demand     │     │ RAG Glossary  │
                        │ Lead Score│       │ Anomaly Det.│  │ Forecast   │     │               │
                        └───────────┘       └─────────────┘  └────────────┘     └───────────────┘
```

**How it works:**

1. The user types a question in the **Streamlit** chat UI.
2. The **FastAPI** backend forwards it to the **Router Agent**.
3. The Router uses Google Gemini to **classify** the query (Sales / Finance / Inventory / Analytics / Greeting).
4. The query is dispatched to the matching **specialized agent**, which uses its own set of tools (SQL, RAG, ML) to produce an answer.
5. Conversation history is maintained per session using **LangChain's RunnableWithMessageHistory**.

## Agents & Tools

| Agent | Domain | Tools |
|-------|--------|-------|
| **Sales Agent** | Customers, leads, orders | SQL write, RAG product search, lead scoring |
| **Finance Agent** | Invoices, payments, policies | SQL read, policy RAG lookup, anomaly detection |
| **Inventory Agent** | Stock, suppliers, purchase orders | SQL read/write, demand forecasting |
| **Analytics Agent** | Cross-domain reporting | NL-to-SQL pipeline with RAG glossary context |

## Tech Stack

- **LLM**: Google Gemini 1.5 Pro (via `langchain-google-genai`)
- **Framework**: LangChain (agents, chains, memory, RAG)
- **Vector Store**: FAISS (for RAG retrieval)
- **Backend**: FastAPI + Uvicorn
- **Frontend**: Streamlit
- **Database**: SQLite (`erp.db`)
- **Deployment**: Docker / Docker Compose / Railway

## Project Structure

```
├── main.py                 # FastAPI backend server
├── app.py                  # Streamlit frontend UI
├── router_agent.py         # Central query classifier & dispatcher
├── sales_agent.py          # Sales & CRM agent with tools
├── finance_agent.py        # Finance agent with tools
├── inventory_agent.py      # Inventory & supply chain agent with tools
├── analytics_agent.py      # Analytics & reporting agent with NL-to-SQL chain
├── erp.db                  # SQLite database (sample data)
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container image for the backend
├── docker-compose.yml      # Multi-service orchestration
├── .env.example            # Template for environment variables
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.11+
- A [Google Gemini API key](https://aistudio.google.com/apikey)

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/agent-driven-erp.git
cd agent-driven-erp

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your actual API key
```

### 3. Run the Backend (Terminal 1)

```bash
python main.py
```

The API will be available at `http://127.0.0.1:8000`.

### 4. Run the Frontend (Terminal 2)

```bash
streamlit run app.py
```

A browser tab will open with the chat interface.

## Docker Deployment

### Local (Docker Compose)

```bash
# Build and start the backend container
docker-compose up --build

# In a separate terminal, start the frontend
streamlit run app.py
```

### Cloud (Railway)

1. Push this repo to GitHub.
2. Create a new project on [Railway](https://railway.app) linked to the repo.
3. Add `GOOGLE_API_KEY` as an environment variable in the Railway dashboard.
4. Railway auto-deploys from the Dockerfile on every push.
5. Generate a public domain in **Settings → Networking**.
6. Update `API_URL` in `app.py` to point to your Railway URL.

## Example Queries

| Domain | Example |
|--------|---------|
| Sales | *"Add a new lead from info@acme.com requesting a quote for 500 units"* |
| Finance | *"What is our company's refund policy?"* |
| Inventory | *"How many units of SKU-0010 do we have in stock?"* |
| Analytics | *"What is our total revenue?"* |
| Forecast | *"Forecast demand for product ID 15 over the next 90 days"* |

## License

This project is provided for educational and demonstration purposes.
