# Sequential workflow using direct HTTP requests to generate a passage, key points, and quiz questions.

from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv
import os
import requests

load_dotenv(override=True)

ENDPOINT_URL = (
    "https://labs.pluralsight.com/labs-ai-proxy/rest/openai/chatgpt-4o/v1/chat/completions"
)
API_KEY = os.environ.get("OPENAI_API_KEY")
MODEL = "gpt-5-mini"


class WorkflowState(TypedDict):
    topic: str
    passage: str
    key_points: str
    questions: str


def call_llm(prompt: str, temperature: float = 0.0) -> str:
    if not API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set in environment or .env file.")

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "prompt": prompt
    }

    response = requests.post(ENDPOINT_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()

    if "response" not in data:
        raise ValueError(f"Unexpected response structure: {data}")

    return data["response"]

def generate_passage(state: WorkflowState):
    topic = state["topic"]
    content = call_llm(f"Write a short informative passage about: {topic}")
    return {"passage": content}


def extract_key_points(state: WorkflowState):
    passage = state["passage"]
    content = call_llm(f"Extract 5 key points from this passage:\n\n{passage}")
    return {"key_points": content}


def generate_questions(state: WorkflowState):
    points = state["key_points"]
    content = call_llm(
        f"Based on these key points, generate 5 short quiz-style questions:\n\n{points}"
    )
    return {"questions": content}


graph_builder = StateGraph(WorkflowState)

graph_builder.add_node("generate_passage", generate_passage)
graph_builder.add_node("extract_key_points", extract_key_points)
graph_builder.add_node("generate_questions", generate_questions)

graph_builder.add_edge(START, "generate_passage")
graph_builder.add_edge("generate_passage", "extract_key_points")
graph_builder.add_edge("extract_key_points", "generate_questions")
graph_builder.add_edge("generate_questions", END)

graph = graph_builder.compile()

final_state = graph.invoke({"topic": "Artificial Intelligence in War"})

print("Topic:\n", final_state["topic"])
print("Generated passage:\n", final_state["passage"])
print("\nKey Points:\n", final_state["key_points"])
print("\nQuestions:\n", final_state["questions"])