"""HealthBot - LangGraph capstone (command-line version).
Setup:
    pip install langchain-google-genai langgraph tavily-python langchain python-dotenv
Run:
    python healthbot_app.py
"""

import os
import sys
from pathlib import Path
from typing import TypedDict, List, Annotated, Literal

from dotenv import load_dotenv
from tavily import TavilyClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, RemoveMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

#load api keys from config.env
ENV_PATH = Path(__file__).resolve().parent / "config.env"
load_dotenv(ENV_PATH)

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

missing = [name for name, val in
           [("TAVILY_API_KEY", TAVILY_API_KEY), ("GEMINI_API_KEY", GEMINI_API_KEY)] if not val]
if missing:
    sys.exit(f"Missing {', '.join(missing)}. Add them to {ENV_PATH}")

TRUSTED_DOMAINS = [
    "nih.gov",              # NIH, MedlinePlus, PubMed, NCBI
    "cdc.gov",
    "who.int",
    "nhs.uk",
    "mayoclinic.org",
    "clevelandclinic.org",
    "hopkinsmedicine.org",
    "health.harvard.edu",
    "medlineplus.gov",
    "cancer.org",
    "heart.org",
    "diabetes.org",
]

client = TavilyClient(api_key=TAVILY_API_KEY)
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=GEMINI_API_KEY,
)


def ask_model(prompt: str) -> str:
    """Invoke the model and always return plain text."""
    content = model.invoke(prompt).content
    if isinstance(content, list):
        return "".join(p["text"] if isinstance(p, dict) else str(p) for p in content)
    return content


#state
class State(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    topic: str
    search_results: str
    summary: str
    quiz_question: str
    user_answer: str
    grade: str
    want_quiz: bool
    want_repeat: bool


#nodes
def get_topic(state: State) -> dict:
    """get the topic to be searched from user"""
    topic = input("What health topic or medical condition would you like to learn about?\n").strip()
    return {"topic": topic, "messages": [HumanMessage(content=topic)]}


def search_topic(state: State) -> dict:
    """perform web search and retrieve results"""
    query = f"{state['topic']}: causes, symptoms and treatment"
    response = client.search(
        query=query,
        max_results=5,
        search_depth="advanced",
        include_domains=TRUSTED_DOMAINS,
    )
    results = response.get("results", [])
    #turn json results into single string
    text = "\n\n".join(r["content"].strip() for r in results if r.get("content"))
    #incase offtopic or erroneous user input
    if not text:
        text = "No information was found from trusted medical sources for this topic."
    return {
        "search_results": text,
        "messages": [AIMessage(content=f"Search results:\n{text}")],
    }


def summarize(state: State) -> dict:
    """summarize the web search results"""
    prompt = f"""You are a helpful HealthBot that explains health information to patients.
Using ONLY the search data below (do not use any outside knowledge), write a
patient-friendly summary of 3-4 paragraphs covering what the condition is, its causes,
symptoms and treatment. Use plain language. Start directly with the summary.

Search data:
{state['search_results']}

Summary:"""
    summary = ask_model(prompt)
    return {"summary": summary, "messages": [AIMessage(content=summary)]}


def display_summary(state: State) -> dict:
    """display summary to the patient"""
    print("\n=== SUMMARY ===\n" + state["summary"] + "\n")
    return {}


def ask_quiz(state: State) -> dict:
    """check if user would like to take a comprehension check"""
    ans = input("Would you like to take a comprehension check? (yes/no): ").strip().lower()
    return {"want_quiz": ans in ("yes", "y")}


def generate_quiz(state: State) -> dict:
    """create question for patient"""
    prompt = f"""You are a quizzer performing a comprehension check on a patient who just read
the summary below. Write exactly ONE question whose answer is explicitly stated in the
summary, so it can be answered and cited from the summary alone.

Summary:
{state['summary']}

Question:"""
    q = ask_model(prompt)
    return {"quiz_question": q, "messages": [AIMessage(content=q)]}


def show_question(state: State) -> dict:
    """display question"""
    print("\n=== QUIZ QUESTION ===\n" + state["quiz_question"])
    return {}


def get_answer(state: State) -> dict:
    """get answer for quiz"""
    ans = input("\nYour answer: ").strip()
    return {"user_answer": ans, "messages": [HumanMessage(content=ans)]}


def grade_answer(state: State) -> dict:
    """evaluate the answer in context of the summary"""
    prompt = f"""You are an answer evaluator. Grade the patient's answer using ONLY the summary
below (not your own knowledge). Give a letter grade (A, B, C, D or F), then explain the
grade. Support your explanation with short quoted excerpts from the summary.

Summary:
{state['summary']}

Question:
{state['quiz_question']}

Patient's answer:
{state['user_answer']}

Grade, explanation and citations:"""
    g = ask_model(prompt)
    return {"grade": g, "messages": [AIMessage(content=g)]}


def show_grade(state: State) -> dict:
    """display grade to patient"""
    print("\n=== GRADE ===\n" + state["grade"] + "\n")
    return {}


def ask_repeat(state: State) -> dict:
    """ask patient if they would like to ask about another topic"""
    ans = input("Would you like to learn about another health topic? (yes/no): ").strip().lower()
    return {"want_repeat": ans in ("yes", "y")}


def reset_state(state: State) -> dict:
    """delete data in state to preserve patient privacy"""
    #passing remove message commands to the add_message reducer in the state
    removals = [RemoveMessage(id=m.id) for m in state["messages"] if m.id]
    return {
        "messages": removals,
        "topic": "",
        "search_results": "",
        "summary": "",
        "quiz_question": "",
        "user_answer": "",
        "grade": "",
        "want_quiz": False,
    }


#routers
def quiz_router(state: State) -> Literal["quiz", "ask_repeat"]:
    return "quiz" if state["want_quiz"] else "ask_repeat"


def repeat_router(state: State) -> Literal["research", "__end__"]:
    if state["want_repeat"]:
        return "research"
    print("Thank you for using HealthBot. Stay healthy!")
    return END


#research subgraph
research = StateGraph(State)
for fn in [get_topic, search_topic, summarize, display_summary]:
    research.add_node(fn.__name__, fn)
research.add_edge(START, "get_topic")
research.add_edge("get_topic", "search_topic")
research.add_edge("search_topic", "summarize")
research.add_edge("summarize", "display_summary")
research.add_edge("display_summary", END)
research_graph = research.compile()

#quiz subgraph
quiz = StateGraph(State)
for fn in [generate_quiz, show_question, get_answer, grade_answer, show_grade]:
    quiz.add_node(fn.__name__, fn)
quiz.add_edge(START, "generate_quiz")
quiz.add_edge("generate_quiz", "show_question")
quiz.add_edge("show_question", "get_answer")
quiz.add_edge("get_answer", "grade_answer")
quiz.add_edge("grade_answer", "show_grade")
quiz.add_edge("show_grade", END)
quiz_graph = quiz.compile()

#main/parent graph
wf = StateGraph(State)
wf.add_node("research", research_graph)   # subgraph as a node
wf.add_node("ask_quiz", ask_quiz)
wf.add_node("quiz", quiz_graph)           # subgraph as a node
wf.add_node("ask_repeat", ask_repeat)
wf.add_node("reset_state", reset_state)

wf.add_edge(START, "research")
wf.add_edge("research", "ask_quiz")
wf.add_conditional_edges("ask_quiz", quiz_router)
wf.add_edge("quiz", "ask_repeat")
wf.add_edge("ask_repeat", "reset_state")
wf.add_conditional_edges("reset_state", repeat_router)

graph = wf.compile()


def main() -> None:
    print("Welcome to HealthBot. Information here is educational and not a substitute "
          "for professional medical advice.\n")
    graph.invoke({"messages": [], "want_quiz": False, "want_repeat": False})


if __name__ == "__main__":
    main()
