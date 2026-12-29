import sys
from pathlib import Path
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.web import cli as stcli
if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None: sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]; sys.exit(stcli.main())

import os 
from typing import TypedDict, Annotated
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from dotenv import load_dotenv


load_dotenv()

# writer llm
writer_llm =  ChatGroq(model="openai/gpt-oss-120b",temperature=0.7)

# state building 
class State(TypedDict):
    topic: str 
    messages: Annotated[list, add_messages]
    draft: str 
    review_feedback: str
    is_approved: bool 
    attempt: int


WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Write engaging, professional "
    "LinkedIn posts about the given topic. "
    "Rules: strong hook in the first line, one clear takeaway, easy to skim "
    "with short paragraphs, roughly 150-200 words, end with an engaging "
    "question or CTA, no hashtags. "
    "If you receive feedback on a previous draft, address every point carefully."
)


def writer_node(state: State) -> dict:
    """Writes (or rewrites) the LinkedIn post."""
    attempt = state.get("attempt", 0) + 1 
    topic = state["topic"]
    previous_feedback = state.get("review_feedback", "")

    print(f"\n[Attempt {attempt}] Writer is drafting the post...")

    if attempt == 1:
        user_message = f"Write a LinkedIn post on this topic: {topic}"
    else:
        user_message = (
            f"Your previous draft on '{topic}' was rejected.\n\n"
            f"Reviewer feedback:\n{previous_feedback}\n\n"
            f"Write a NEW improved LinkedIn post that fixes every issue mentioned."
        )

    messages = [("system", WRITER_SYSTEM_PROMPT), ("human", user_message)]
    response = writer_llm.invoke(messages)

    draft = response.content
    print(f"\n[Draft ready]\n{'-' * 55}\n{draft}\n{'-' * 55}")

    return {
        "draft": draft,
        "attempt": attempt
    }


def human_review_node(state: State) -> dict:
    """Pauses the graph and waits for the human to approve or give feedback."""
    print(f"\n[Reached human review — Attempt {state['attempt']}]")

    human_response = interrupt({
        "draft": state["draft"],
        "attempt": state["attempt"],
        "instruction": "Type 'approved' to accept, or type your feedback to request a rewrite."
    })

    response = human_response.strip()

    if response.lower() in ["approved", "approve", "yes", "ok", "good"]:
        return {
            "is_approved": True,
            "review_feedback": "Approved by human."
        }
    else:
        return {
            "is_approved": False,
            "review_feedback": response
        }


def should_stop_looping(state: State):
    if state['is_approved']:
        print("\n[Post approved by human. Ending workflow.]")
        return END
    if state['attempt'] >= 3:
        print("\n[Reached max 3 attempts. Ending with last draft.]")
        return END 
    print(f"\n[Rejected. Looping back to writer for attempt {state['attempt'] + 1}...]")
    return "writer"


# build the graph 
graph = StateGraph(State)

graph.add_node("writer", writer_node)
graph.add_node("human_review", human_review_node)

graph.add_edge(START, "writer")
graph.add_edge("writer", "human_review")

graph.add_conditional_edges(
    "human_review",
    should_stop_looping,
    {
        "writer": "writer",
        END: END,
    },
)
st.set_page_config(page_title="Human Review Studio", page_icon="✍️", layout="centered")

if "hitl_app" not in st.session_state: st.session_state.hitl_app = graph.compile(checkpointer=MemorySaver())
app = st.session_state.hitl_app
import uuid
st.markdown("<style>.stApp {background: radial-gradient(ellipse at top, #eaf0ff 0%, #f8faff 65%);}</style>", unsafe_allow_html=True)
st.title("✍️ Human Review Studio")
st.caption("Draft a LinkedIn post, then approve it or request a rewrite")
if "hitl_result" not in st.session_state: st.session_state.hitl_result = None
if "hitl_thread" not in st.session_state: st.session_state.hitl_thread = str(uuid.uuid4())
topic = st.text_input("Post topic")
start = st.button("Generate draft", disabled=not topic.strip())
if start: st.session_state.hitl_thread = str(uuid.uuid4()); st.session_state.hitl_result = None
config = {"configurable": {"thread_id": st.session_state.hitl_thread}}
try: generated = app.invoke({"topic": topic.strip(), "messages": [], "draft": "", "review_feedback": "", "is_approved": False, "attempt": 0}, config=config) if start else None
except Exception as exc: st.error("Could not generate the draft. Check your Groq API key and connection."); st.exception(exc); generated = None
if generated: st.session_state.hitl_result = generated
result = st.session_state.hitl_result
pending = result["__interrupt__"][0].value if result and "__interrupt__" in result else None
if pending: st.subheader(f"Draft for review — attempt {pending['attempt']}"); st.markdown(pending["draft"])
feedback = st.text_area("Feedback for a rewrite", key=f"feedback_{st.session_state.hitl_thread}_{pending['attempt']}") if pending else ""
approve = st.button("Approve draft", disabled=pending is None)
rewrite = st.button("Request rewrite", disabled=pending is None or not feedback.strip())
response = "approved" if approve else (feedback.strip() if rewrite else None)
try: resumed = app.invoke(Command(resume=response), config=config) if response else None
except Exception as exc: st.error("Could not resume the review."); st.exception(exc); resumed = None
if resumed: st.session_state.hitl_result = resumed; st.rerun()
if result and pending is None: st.success("Approved" if result.get("is_approved") else "Maximum attempts reached; showing the last draft."); st.markdown(result.get("draft", ""))

