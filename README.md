# Agentic AI Workflows

A collection of LangGraph agent patterns with Streamlit interfaces: sequential, parallel, conditional RAG, iterative review, and human-in-the-loop.

## Workflows

| Pattern | UI file | What it does |
| --- | --- | --- |
| Sequential | `2.sequentional_workflow_UI.py` | Generates a script through a sequence of steps. |
| Parallel | `4.parallel_workflow_UI.py` | Reviews text for toxicity, cultural sensitivity, and copyright/originality risk in parallel. |
| Conditional RAG | `6.conditional_rag_UI.py` | Campus AI routes questions and retrieves from the academic handbook and fee structure PDFs. |
| Iterative | `8.iterative_workflow_UI.py` | Drafts a LinkedIn post, uses web search when needed, and revises against reviewer feedback. |
| Human-in-the-loop | `10.humanintheloop_UI.py` | Generates a draft, pauses for a person to approve or request a rewrite, then resumes. |

The corresponding numbered Python files without `_UI` contain the original workflow examples. The UIs are independent Streamlit apps.

## Prerequisites

Python 3.14 was used for the local tests. An internet connection and a Groq API key are needed for model calls. The iterative app also needs a Tavily API key for web search.

The conditional RAG app additionally needs Ollama running locally with the `bge-m3:latest` embedding model. Keep `academics_handbook.pdf` and `fee_structure.pdf` in the project folder. Initial indexing can take time.

## Setup

1. Open a terminal in the project folder.
2. Create a virtual environment: `python3 -m venv .venv`
3. Activate it: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows).
4. Install dependencies: `python -m pip install -r requirements.txt`
5. Copy .env.example to .env and fill in your Groq API key and, for web search, your Tavily API key. Never commit .env.
6. For conditional RAG, start Ollama and run: ollama pull bge-m3

## Run

Run one app at a time from the project folder with the environment activated:

- Sequential: python -m streamlit run 2.sequentional_workflow_UI.py
- Parallel: python -m streamlit run 4.parallel_workflow_UI.py
- Conditional RAG: python -m streamlit run 6.conditional_rag_UI.py
- Iterative: python -m streamlit run 8.iterative_workflow_UI.py
- Human review: python -m streamlit run 10.humanintheloop_UI.py

Open the local URL printed by Streamlit. Stop the app with Ctrl+C. For multiple apps, add a different --server.port value to each command.

## Configuration

After downloading, copy .env.example to a new file named .env in the project folder. Set GROQ_API_KEY to your own Groq key and TAVILY_API_KEY to your own Tavily key for iterative web search. The example file contains only blank placeholders.

Get keys from the official dashboards:
- Groq: https://console.groq.com/keys
- Tavily: https://app.tavily.com/

## Using the apps

Enter a topic or text and run the selected workflow. In Human Review Studio, generate a draft, inspect it, and approve it or request a rewrite. Review model output before using it; scores and RAG responses are not guarantees.

## Troubleshooting

- Missing key: check the variable names in .env, then restart the app.
- Groq errors or rate limits: check the key, model availability, and account limits. Each UI specifies its model name.
- Conditional indexing: check the PDFs, Ollama service, and bge-m3 model.
- Import errors: activate the environment and reinstall requirements.txt.
- Port in use: stop the other app or choose a different port.

Prompts are sent to Groq; iterative web search also uses Tavily. Do not enter information you do not want to send to those services.

## File and agent guide

- 1.sequentional_workflow.py: Original sequential graph. The editor, script writer, and translator nodes pass state through a fixed sequence.
- 2.sequentional_workflow_UI.py: Streamlit Script Studio for the sequential graph; displays results for the user.
- 3.parallel_workflow.py: Original parallel graph with toxicity, copyright, and cultural review nodes. Their scores are merged.
- 4.parallel_workflow_UI.py: Content Safety Studio interface for running and viewing those checks.
- 5.conditional_ workflow.py: Original conditional graph. A classifier routes academic and fee questions to their respective retrievers, or general questions to a general node; a response node produces the answer.
- 6.conditional_rag_UI.py: Campus AI interface. It loads the two PDFs, builds retrievers, routes questions, and shows answers and sources.
- 7.iterative_workflow.py: Original iterative graph. A writer drafts, a tool supplies search information, and a reviewer guides revisions in a loop.
- 8.iterative_workflow_UI.py: Streamlit interface for the iterative workflow and its review cycle.
- 9.humanintheloop.py: Original human-in-the-loop graph. A writer creates a draft and the graph pauses for human review before continuing.
- 10.humanintheloop_UI.py: Streamlit interface to submit a topic, review the draft, and resume the human-in-the-loop workflow.
- academics_handbook.pdf and fee_structure.pdf: Source documents for the conditional retrieval workflow.
- requirements.txt: Python dependencies for the workflows and interfaces.
- .env.example: Blank environment-variable template. Copy it to .env and add your own keys locally.
- .gitignore: Excludes local secrets and generated files from Git.
- README.md: Project overview, setup, usage, and file guide. The local .env holds keys and must not be committed.
