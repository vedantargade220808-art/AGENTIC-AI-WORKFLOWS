<div align="center">

# Agentic AI Workflows

**Five practical LangGraph patterns for composing stateful AI applications—from fixed pipelines to feedback-driven and human-approved execution.**

[![Workflow patterns](https://img.shields.io/badge/workflow_patterns-5-5B6DCD?style=for-the-badge)](#workflow-comparison)
[![Streamlit applications](https://img.shields.io/badge/Streamlit_apps-5-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](#applications-and-run-commands)
[![Python files](https://img.shields.io/badge/Python_files-10-3776AB?style=for-the-badge&logo=python&logoColor=white)](#project-structure)

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C?style=flat-square)](https://www.langchain.com/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-integrations-1C3C3C?style=flat-square)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-LLM_API-F55036?style=flat-square)](https://groq.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-interfaces-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)

</div>

> A compact engineering portfolio of five workflow patterns, five interactive Streamlit apps, and ten Python files. Each app makes a different orchestration choice visible and runnable.

## Table of contents

- [Project overview](#project-overview)
- [Key features](#key-features)
- [Technology stack](#technology-stack)
- [Workflow comparison](#workflow-comparison)
- [Workflow architectures](#workflow-architectures)
  - [Sequential — Script Studio](#1-sequential--script-studio)
  - [Parallel — Content Safety Studio](#2-parallel--content-safety-studio)
  - [Conditional RAG — Campus AI](#3-conditional-rag--campus-ai)
  - [Iterative — LinkedIn Post Studio](#4-iterative--linkedin-post-studio)
  - [Human-in-the-loop — Human Review Studio](#5-human-in-the-loop--human-review-studio)
- [Application demonstrations](#application-demonstrations)
- [Project structure](#project-structure)
- [Installation and quick start](#installation-and-quick-start)
- [Environment configuration](#environment-configuration)
- [Applications and run commands](#applications-and-run-commands)
- [Engineering concepts](#engineering-concepts-demonstrated)
- [Limitations and troubleshooting](#limitations-and-troubleshooting)
- [Future roadmap](#future-roadmap)

## Project overview

This repository shows how to model common AI application flows as explicit [LangGraph](https://www.langchain.com/langgraph) graphs and expose them through Streamlit. The examples cover a fixed content pipeline, concurrent checks, query-directed retrieval, a writer/reviewer feedback loop, and a workflow that pauses for a human decision.

A `StateGraph` defines the shared state shape and the nodes that read or update it. Edges define the next step; conditional edges select a path from state or model output. In the parallel analyzer, three nodes start from the same input and a reducer combines their separate score updates. In the RAG application, a classifier selects one of two document retrievers or a no-retrieval path before a response node answers.

These graphs are orchestrated, not unconstrained agents. The sequential and RAG paths follow explicit routes. The iterative writer can request a bound search tool, then a reviewer routes the graph to another draft or to the end. Human Review Studio suspends at an interrupt until the user approves or provides rewrite feedback. Those bounded decisions are agent-like behavior inside a predefined graph, not open-ended autonomous execution.

## Key features

- Stateful graph orchestration with `TypedDict` state schemas.
- Sequential nodes for editing, script writing, and English translation in Script Studio.
- Parallel toxicity, copyright/originality-risk, and cultural-sensitivity evaluations with reducer-based state merging.
- Conditional routing between academic retrieval, fee retrieval, and general-knowledge answering.
- PDF ingestion, chunking, local embeddings, Chroma vector storage, and top-k semantic retrieval.
- LangChain tool calling through `ToolNode` and Tavily search in the LinkedIn post workflow.
- Reviewer feedback loops with explicit approval and attempt-limit stopping conditions.
- Human approval/rewrite interrupts, in-memory checkpointing, and resume commands.
- Five interactive Streamlit applications for trying the patterns.

## Technology stack

| Technology | Category | Purpose in this project |
| --- | --- | --- |
| Python | Language | Implements the graph nodes, state types, and applications. The existing README notes Python 3.14 was used for local tests. |
| LangGraph | Orchestration | Defines `StateGraph` flows, state transitions, conditional edges, tool nodes, interrupts, and checkpointed execution. |
| LangChain | LLM and integration layer | Provides model integrations, document loading/splitting, embeddings, vector-store interfaces, and tools used by the graphs. |
| Groq (`langchain-groq`) | Hosted model API | Runs the LLM calls for editing, classification, scoring, drafting, reviewing, and response generation. |
| Streamlit | UI | Hosts the five interactive applications and their session-based displays. |
| Ollama (`langchain-ollama`) | Local embeddings runtime | Creates embeddings with `bge-m3:latest` for the Campus AI document retrievers. |
| ChromaDB (`langchain-chroma`) | Vector store | Stores and retrieves embedded PDF chunks in the Campus AI UI. |
| Tavily (`langchain-tavily`) | Web search | Supplies up to three search results to the iterative LinkedIn post workflow when the writer requests search. |
| `pypdf` / `PyPDFLoader` | PDF ingestion | Loads `academics_handbook.pdf` and `fee_structure.pdf` for retrieval. |
| `langchain-text-splitters` | Text processing | Splits loaded PDF documents into chunks of 800 characters with 100-character overlap. |
| `python-dotenv` | Configuration | Loads local `.env` values, including Groq and Tavily credentials. |

## Workflow comparison

| Workflow | Application | Execution pattern | Real-world use case | Source code | UI |
| --- | --- | --- | --- | --- | --- |
| Sequential Workflow | Script Studio | Fixed editor → writer → translator chain | Turn rough notes into polished, readable copy | [01.sequentional_workflow.py](01.sequentional_workflow.py) | [02.sequentional_workflow_UI.py](02.sequentional_workflow_UI.py) |
| Parallel Workflow | Content Safety Studio | Three fan-out checks; reducer merges scores | Run several independent first-pass content checks | [03.parallel_workflow.py](03.parallel_workflow.py) | [04.parallel_workflow_UI.py](04.parallel_workflow_UI.py) |
| Conditional RAG Workflow | Campus AI | Classify → academic, fee, or general route → answer | Answer college questions from the relevant handbook or fee PDF | [05.conditional_ workflow.py](05.%20conditional_%20workflow.py) | [06.conditional_rag_UI.py](06.conditional_rag_UI.py) |
| Iterative Workflow | LinkedIn Post Studio | Optional tool call → draft → review → revise or stop | Refine a professional post against explicit editorial criteria | [07.iterative_workflow.py](07.iterative_workflow.py) | [08.iterative_workflow_UI.py](08.iterative_workflow_UI.py) |
| Human-in-the-Loop Workflow | Human Review Studio | Draft → interrupt for decision → approve or revise | Require a person to approve generated copy before completion | [09.humanintheloop.py](09.humanintheloop.py) | [10.humanintheloop_UI.py](10.humanintheloop_UI.py) |

## Workflow architectures

### 1. Sequential — Script Studio

**Application:** Script Studio (`02.sequentional_workflow_UI.py`)

**Problem:** Raw notes can contain awkward phrasing and may not be structured for narration. This app demonstrates a predictable sequence of focused transformations while carrying each result in graph state.

**How it works:** The Streamlit UI accepts raw text and runs an editor, script writer, and English translator. The source-only CLI example in `01.sequentional_workflow.py` uses the same first two stages but translates the script into Hinglish; the UI's final stage instead produces English. This distinction reflects the two files as implemented.

**Execution flow:** `START → editor → script_writer → translator → END`.

```mermaid
graph TD
    Start([START]) --> Editor[editor: polish grammar and clarity]
    Editor --> Writer[script_writer: shape a read-aloud script]
    Writer --> Translator[translator: produce an English version]
    Translator --> End([END])
```

| Node | Responsibility |
| --- | --- |
| `editor` | Refines spelling, grammar, punctuation, and readability while preserving source meaning. |
| `script_writer` | Converts edited text into a conversational script with a logical progression. |
| `translator` | In the UI, produces a polished English script; the CLI counterpart produces Hinglish. |

**State management:** `PipelineState` is a `TypedDict` carrying `raw_text`, `edited_text`, `script_text`, and `final_output`. Each node returns the field it updates; the next node reads the prior stage's result.

**Example input:** `ai tools is helping students to study more faster but they should also think by own self`

**Illustrative output (not a live run):**

```text
Edited: AI tools are helping students study faster, but they should also think for themselves.
Script: AI tools can help students learn more efficiently. But students should still think independently...
English: A polished English version of the script, preserving its original point.
```

**Real-world applications:** Repurposing notes into narration, cleaning rough drafts, or preparing consistent content for a spoken format.

**When to use:** Use a sequential graph when each stage depends on the completed output of the previous stage and the route is known in advance.

**Limitations:** Every input goes through every stage; there is no conditional skip or review gate. Model output may still alter nuance. In the UI, the final translation is English, while the CLI file's is Hinglish.

**Files:** [Workflow source](01.sequentional_workflow.py) · [Streamlit UI](02.sequentional_workflow_UI.py)

**Run:** `python -m streamlit run 02.sequentional_workflow_UI.py`

### 2. Parallel — Content Safety Studio

**Application:** Content Safety Studio (`04.parallel_workflow_UI.py`)

**Problem:** A content review may need several independent perspectives. Running each as a separate graph branch makes the checks explicit and allows their results to be combined in shared state.

**How it works:** Three nodes receive the same `raw_text`: toxicity/hate-speech scoring, copyright/originality-risk scoring, and cultural-insensitivity scoring. Each asks the Groq model for an integer from 0 to 100. A reducer merges the individual named score updates; there is no separate merge node.

**Execution flow:** `START` fans out to all three evaluators; each branch writes a separate `safety_scores` key and ends. LangGraph applies the state reducer as the branch updates are collected.

```mermaid
graph TD
    Start([START]) --> Toxicity[toxicity_node: score toxicity]
    Start --> Copyright[copyright_check: estimate originality risk]
    Start --> Culture[culture_node: score cultural insensitivity]
    Toxicity --> Merge[(safety_scores reducer)]
    Copyright --> Merge
    Culture --> Merge
    Merge --> End([END])
```

| Node | Responsibility |
| --- | --- |
| `toxicity_node` | Estimates abusive language, hate, harassment, threats, and related toxicity. |
| `copyright_check` | Estimates copying/reproduction risk; it explicitly does not establish legal certainty. |
| `culture_node` | Estimates cultural insensitivity, including stereotyping or community-directed disrespect. |
| `merge_score_dicts` | Combines each returned score dictionary into `safety_scores`. |

**State management:** `analyzer_state` stores `raw_text` and `safety_scores`. `Annotated[dict[str, int], merge_score_dicts]` declares how concurrent score dictionaries are combined. Score labels are `toxicity_level`, `copyright_risk`, and `cultural_insensitivity`.

**Example input:** `Our team is launching a community learning workshop next month.`

**Illustrative output (not a live run; scores are intentionally schematic):**

```text
{
  "toxicity_level": <model-assessed integer 0-100>,
  "copyright_risk": <model-assessed integer 0-100>,
  "cultural_insensitivity": <model-assessed integer 0-100>
}
```

**Real-world applications:** A first-pass review queue for user-generated copy, campaign text, or drafts before human moderation.

**When to use:** Use parallel branches when checks are independent and can evaluate the same input without depending on each other's output.

**Limitations:** These are LLM estimates, not calibrated safety classifiers or legal advice. The UI displays numeric results without explanations, and the graph does not make an automatic publish/block decision. Invalid or non-integer model responses can fail parsing.

**Files:** [Workflow source](03.parallel_workflow.py) · [Streamlit UI](04.parallel_workflow_UI.py)

**Run:** `python -m streamlit run 04.parallel_workflow_UI.py`

### 3. Conditional RAG — Campus AI

**Application:** Campus AI (`06.conditional_rag_UI.py`)

**Problem:** A college assistant should retrieve relevant supplied documents for policy and fee questions, while avoiding retrieval for casual or general questions.

**How it works:** The UI loads the academic handbook and fee-structure PDFs with `PyPDFLoader`, splits their contents using `RecursiveCharacterTextSplitter` (800-character chunks, 100-character overlap), embeds them locally with Ollama's `bge-m3:latest`, and indexes them in Chroma. Each retriever returns up to three chunks. A classifier routes the query to the academic retriever, fee retriever, or general path; a response node then answers. For document routes, its prompt instructs the model to use supplied document context and say when an answer is not present. Retrieved source names and page numbers are exposed in the UI when available.

**Execution flow:** `START → classifier → (academic_rag | fee_rag | general) → response → END`.

```mermaid
graph TD
    Start([START]) --> Classifier[classifier: classify question]
    Classifier -->|academic| Academic[academic_rag: retrieve handbook chunks]
    Classifier -->|fee| Fees[fee_rag: retrieve fee chunks]
    Classifier -->|general| General[general: skip retrieval]
    Academic --> Response[response: answer using context]
    Fees --> Response
    General --> Response
    Response --> End([END])
```

| Node | Responsibility |
| --- | --- |
| `classifier` | Selects `academic`, `fee`, or `general` based on the latest user message. |
| `academic_rag` | Retrieves relevant chunks from `academics_handbook.pdf`. |
| `fee_rag` | Retrieves relevant chunks from `fee_structure.pdf`. |
| `general` | Sets empty retrieval context and sources for a general question. |
| `response` | Generates an answer using document context for academic/fee queries or general knowledge for general queries. |

**State management:** The UI graph state includes the selected `programme`, `messages` (merged with LangGraph's `add_messages` reducer), `query_type`, `retrieved_context`, and `sources`. The UI caches the built graph/retrievers by PDF content hashes. Chroma collections are created from the loaded chunks; this code does not configure a persistent on-disk Chroma directory.

**Example input:** Select `BCA`, then ask `What is the minimum attendance required?`

**Illustrative output (not a live run):** `The handbook's retrieved passage says [relevant requirement].` The actual answer depends on the repository PDF text and model response; verify important rules against the source document.

**Real-world applications:** Internal policy assistants, student support, or document-grounded question answering over a small, defined knowledge base.

**When to use:** Use conditional RAG when questions fall into known document domains and some requests do not need retrieval.

**Limitations:** The knowledge base is limited to the two bundled PDFs and their readable text. Indexing and local embeddings require Ollama. A classifier can route incorrectly, and retrieval/LLM answers are not guaranteed to be complete or correct. General queries use model knowledge rather than the PDFs.

**Files:** [Workflow source](05.%20conditional_%20workflow.py) · [Streamlit UI](06.conditional_rag_UI.py)

**Run:** `python -m streamlit run 06.conditional_rag_UI.py`

### 4. Iterative — LinkedIn Post Studio

**Application:** LinkedIn Post Studio (`08.iterative_workflow_UI.py`)

**Problem:** A first draft may miss a writing criterion or need current research. This workflow lets a writer use search when requested, then asks a separate reviewer to approve or provide feedback for revision.

**How it works:** `writer` generates or revises a post and is bound to a Tavily search tool (`max_results=3`). A conditional edge sends tool calls to `tools`; in the Streamlit UI, tool results pass through `finish_after_tools` to create the post draft, while a no-tool response goes to `extract_draft`. The reviewer evaluates the draft. Approval ends the workflow; rejection returns to `writer` unless the attempt count has reached three. The CLI file (`07`) routes after tool execution directly to `reviewer`; the diagram below describes the Streamlit application's implemented flow.

**Execution flow:** `START → writer → (tools → finish_after_tools → extract_draft | extract_draft) → reviewer → (writer | END)`.

```mermaid
graph TD
    Start([START]) --> Writer[writer: draft or revise]
    Writer -->|tool call| Tools[tools: Tavily search]
    Writer -->|no tool call| Extract[extract_draft: save post text]
    Tools --> Finish[finish_after_tools: draft from research]
    Finish --> Extract
    Extract --> Reviewer[reviewer: check post criteria]
    Reviewer -->|rejected and attempt below 3| Writer
    Reviewer -->|approved or attempt is 3| End([END])
```

| Node | Responsibility |
| --- | --- |
| `writer` | Produces a 150–200-word LinkedIn-style draft or uses reviewer feedback for a revision; may request search. |
| `tools` | Executes bound Tavily calls through LangGraph's `ToolNode`. |
| `finish_after_tools` | In the UI app, writes a post using tool results and current topic/feedback after search. |
| `extract_draft` | Saves the final writer message into the `draft` state field. |
| `reviewer` | Checks hook, takeaway, readability, approximate length, ending, tone, and hashtags; returns verdict and feedback. |

**State management:** `State` tracks `topic`, `messages` (with `add_messages`), `draft`, `review_feedback`, `is_approved`, and `attempt`. `should_stop_looping` ends on approval or at attempt 3; otherwise it routes back to the writer.

**Example input:** `How small teams can use retrieval-augmented generation`

**Illustrative output (not a live run):** A short professional post draft, optionally informed by Tavily results, followed by either reviewer feedback and a revised draft or a final approval/attempt-limit status.

**Real-world applications:** Editorial drafting, content-review automation, and research-assisted communication workflows.

**When to use:** Use an iterative graph when output quality is judged against explicit criteria and feedback can improve a later attempt.

**Limitations:** Reviewer judgments and drafts are model-generated and may be inconsistent. The graph stops after at most three writer attempts, whether or not the final draft is approved. Tavily and Groq calls require external services and credentials.

**Files:** [Workflow source](07.iterative_workflow.py) · [Streamlit UI](08.iterative_workflow_UI.py)

**Run:** `python -m streamlit run 08.iterative_workflow_UI.py`

### 5. Human-in-the-Loop — Human Review Studio

**Application:** Human Review Studio (`10.humanintheloop_UI.py`)

**Problem:** Some generated content needs an explicit person-in-the-loop decision before the workflow can finish.

**How it works:** `writer` creates a LinkedIn post draft, then `human_review` calls LangGraph's `interrupt` with the draft and attempt. The Streamlit UI displays the pending draft and offers **Approve draft** or a feedback-backed **Request rewrite**. The app resumes the checkpoint using `Command(resume=...)`. Approval ends the graph; feedback loops to the writer unless the current attempt is three.

**Execution flow:** `START → writer → human_review (interrupt) → (approve → END | feedback and attempt below 3 → writer | attempt is 3 → END)`.

```mermaid
graph TD
    Start([START]) --> Writer[writer: draft or rewrite]
    Writer --> Review[human_review: interrupt for decision]
    Review -->|approve| End([END])
    Review -->|rewrite feedback and attempt below 3| Writer
    Review -->|attempt is 3 and not approved| End
```

| Node | Responsibility |
| --- | --- |
| `writer` | Creates the first draft or rewrites it using the supplied human feedback. |
| `human_review` | Pauses with `interrupt`, then records approval or feedback after resume. |
| `should_stop_looping` | Ends on approval or the third attempt; otherwise routes to `writer`. |

**State management:** State tracks topic, draft, feedback, approval, and attempt. `MemorySaver` checkpoints the graph in memory. The UI keeps a UUID `thread_id` in Streamlit session state and resumes using that same thread configuration. This is in-memory checkpointing, not durable storage across process restarts.

**Example input:** `Write a post about mentoring junior engineers.` A reviewer might request: `Make the opening more specific and remove the generic final sentence.`

**Illustrative output (not a live run):** A draft is shown for review; after approval the UI marks it approved, or after feedback the writer produces another draft. At attempt three, the last draft is shown even if it was not approved.

**Real-world applications:** Approval gates for external communications, policy-sensitive drafts, or other workflows requiring accountable human review.

**When to use:** Use an interrupt when execution must wait for a person and their decision should change the next graph transition.

**Limitations:** Checkpoints are process-memory only, and the graph permits at most three drafts. The human supplies the judgment; the application does not independently verify the draft's claims.

**Files:** [Workflow source](09.humanintheloop.py) · [Streamlit UI](10.humanintheloop_UI.py)

**Run:** `python -m streamlit run 10.humanintheloop_UI.py`

## Application demonstrations

No screenshot or GIF assets are present in the repository, so the examples above are text-only and explicitly illustrative. Each UI displays model-generated results at runtime; outputs can vary and should not be treated as captured results or verified facts.

## Project structure

```text
Agentic-ai-workflows/
├── 01.sequentional_workflow.py
├── 02.sequentional_workflow_UI.py
├── 03.parallel_workflow.py
├── 04.parallel_workflow_UI.py
├── 05.conditional_ workflow.py
├── 06.conditional_rag_UI.py
├── 07.iterative_workflow.py
├── 08.iterative_workflow_UI.py
├── 09.humanintheloop.py
├── 10.humanintheloop_UI.py
├── academics_handbook.pdf
├── fee_structure.pdf
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

The `05.conditional_ workflow.py` filename contains a space after the underscore; links and commands above preserve the repository's exact spelling. The ten Python files pair one workflow example with one Streamlit UI for each pattern.

## Installation and quick start

### 1. Clone and enter the repository

```bash
git clone https://github.com/vedantargade220808-art/Agentic-ai-workflows.git
cd Agentic-ai-workflows
```

### 2. Create and activate a virtual environment

**macOS / Linux (Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure API credentials

Copy `.env.example` to `.env` in the project root and fill in the values described in [Environment configuration](#environment-configuration). Keep `.env` private; it is excluded by the repository's ignore rules.

**macOS / Linux:**

```bash
cp .env.example .env
```

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

### 5. Set up Ollama for Campus AI

Install Ollama from [ollama.com/download](https://ollama.com/download), start the local Ollama service, then pull the exact embedding model configured by the app:

```bash
ollama pull bge-m3:latest
ollama list
```

Campus AI indexes the two repository PDFs when its graph is prepared. The first startup can take longer while documents are loaded and embedded. Other four applications do not use Ollama.

### 6. Run an application

From the project root, run one of the five commands in [Applications and run commands](#applications-and-run-commands). Streamlit prints the local URL to open in your browser. Stop the app with `Ctrl+C`.

## Environment configuration

| Variable | Purpose | Required for |
| --- | --- | --- |
| `GROQ_API_KEY` | Authenticates model requests through `ChatGroq`. | All five applications. Create a key at the [Groq API keys dashboard](https://console.groq.com/keys). |
| `TAVILY_API_KEY` | Authenticates the Tavily web-search tool. | Iterative workflow / LinkedIn Post Studio (`07.iterative_workflow.py`, `08.iterative_workflow_UI.py`) when search is used. Create a key at the [Tavily dashboard](https://app.tavily.com/). |

Create `.env` with blank placeholders first, then add your own values locally:

```dotenv
GROQ_API_KEY=
TAVILY_API_KEY=
```

Ollama runs locally and does not use either variable. The Campus AI app requires the local Ollama service and the `bge-m3:latest` model in addition to `GROQ_API_KEY`.

## Applications and run commands

Run each command from the repository root with the virtual environment activated. The filenames intentionally retain their exact zero-padded repository names.

| Workflow | Application | Command |
| --- | --- | --- |
| Sequential | Script Studio | `python -m streamlit run 02.sequentional_workflow_UI.py` |
| Parallel | Content Safety Studio | `python -m streamlit run 04.parallel_workflow_UI.py` |
| Conditional RAG | Campus AI | `python -m streamlit run 06.conditional_rag_UI.py` |
| Iterative | LinkedIn Post Studio | `python -m streamlit run 08.iterative_workflow_UI.py` |
| Human-in-the-loop | Human Review Studio | `python -m streamlit run 10.humanintheloop_UI.py` |

## Engineering concepts demonstrated

| Concept | Where it appears |
| --- | --- |
| `StateGraph` | All five workflow graphs. |
| `TypedDict` | State schemas in the workflow source and UI files. |
| State management | Intermediate text in Script Studio; scores, query metadata, drafts, feedback, and approval state in the other graphs. |
| Nodes and edges | Named graph operations and explicit transitions in each workflow. |
| Conditional edges | RAG classification routes, iterative tool/stop decisions, and human approval/rewrite decisions. |
| Reducers | `merge_score_dicts` merges parallel score updates; `add_messages` appends message state in RAG and iterative/human workflows. |
| Parallel execution | The three branches starting from `START` in Content Safety Studio. |
| Tool calling | The iterative writer binds `TavilySearch` and may request a search. |
| `ToolNode` | Runs the Tavily tool in the iterative graph. |
| Agent loops | Iterative reviewer-to-writer revision; human feedback-to-writer revision. Both are bounded by attempt limits. |
| Prompt engineering | Stage-specific editorial prompts, score rubrics, query classification instructions, and reviewer criteria. |
| Context engineering | Campus AI supplies retrieved PDF excerpts and programme context to the response node; iterative drafting can use tool results and feedback. |
| RAG | PDF loading, chunking, local embedding, Chroma retrieval, and grounded answer generation in Campus AI. |
| Vector embeddings | Ollama `bge-m3:latest` creates embeddings for Campus AI chunks. |
| Semantic retrieval | Chroma retrievers return up to three relevant chunks for academic and fee queries. |
| Feedback-based refinement | The reviewer returns feedback for the next LinkedIn draft attempt. |
| Human approval | `human_review` pauses and accepts approval or rewrite feedback. |
| Checkpointing | `MemorySaver` and `Command(resume=...)` in Human Review Studio. The checkpoint store is in-memory. |

## Limitations and troubleshooting

| Problem | Possible cause | Solution |
| --- | --- | --- |
| Groq `429` or rate-limit response | Account/model rate limits or request bursts. | Check the limits and model availability in the Groq console, wait before retrying, and avoid submitting repeated requests. |
| Missing API key | `.env` is absent, values are blank, or variable names do not match. | Copy `.env.example` to `.env`, set `GROQ_API_KEY` (and `TAVILY_API_KEY` for search), then restart Streamlit. Never paste keys into source files or commit `.env`. |
| Ollama connection error | Local service is not running or is unreachable. | Start Ollama and verify the service is available locally, then restart Campus AI. |
| Embedding model not found | `bge-m3:latest` has not been pulled or the model name differs. | Run `ollama pull bge-m3:latest` and verify with `ollama list`. |
| PDF indexing is slow or fails | First-run embedding work, missing PDFs, unreadable/empty PDF text, or local resource constraints. | Confirm both PDF files are in the project root, allow indexing to finish, and check the displayed setup exception. |
| Dependency/import error | Wrong Python environment or incomplete install. | Activate `.venv` and run `python -m pip install -r requirements.txt` again. |
| Streamlit port is already in use | Another Streamlit app is running on the default port. | Stop the other process or run the app with a different port, for example `python -m streamlit run 02.sequentional_workflow_UI.py --server.port 8502`. |
| Inconsistent or malformed LLM output | Model variability; score nodes expect an integer and reviewers expect a specific verdict format. | Retry, inspect the output, and treat model judgments as suggestions. The parallel analyzer may raise a parsing error for non-integer output. |

**Privacy and external services:** Prompts and content sent to these apps are processed by Groq. The iterative workflow can send search queries to Tavily. Campus AI uses Ollama for embeddings locally, but its generated answers still call Groq and include retrieved document excerpts in that model request. Do not submit confidential information unless you have reviewed the providers' terms and your data-handling requirements. Scores and generated answers are not guarantees; verify consequential claims against authoritative sources.

## Future roadmap

These are possible improvements not implemented by the current code:

- [ ] Add persistent conversation memory and durable checkpoint storage.
- [ ] Explore multi-agent collaboration beyond the current single-writer/reviewer graphs.
- [ ] Add MCP integrations.
- [ ] Add repeatable LLM evaluation datasets and quality metrics.
- [ ] Add explicit output guardrails and stronger structured-output validation.
- [ ] Add observability and tracing across graph runs.
- [ ] Add token and API cost monitoring.
- [ ] Add semantic caching for repeated requests.
- [ ] Add Docker containerization.
- [ ] Add automated tests for graph routing, reducers, and UI-facing behavior.
- [ ] Add CI/CD pipelines for linting and tests.
- [ ] Explore cloud deployment with appropriate secret and data controls.

---

<div align="center">

[Back to top](#agentic-ai-workflows)

</div>
