# Smart Email Support Assistant - Conditional Routing Example

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict, Literal
from dotenv import load_dotenv
import os
import requests

#load_dotenv()
#llm = ChatOpenAI(model="gpt-4o-mini")

load_dotenv(override=True)

ENDPOINT_URL = (
    "https://labs.pluralsight.com/labs-ai-proxy/rest/openai/chatgpt-4o/v1/chat/completions"
)
API_KEY = os.environ.get("OPENAI_API_KEY")
MODEL = "gpt-4o"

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


class SupportState(TypedDict):
    email_text: str
    cleaned_text: str
    category: str
    response: str
    summary: str

def preprocess_email(state: SupportState):
    text = state["email_text"].strip().lower()
    return {"cleaned_text": text}

def categorize_email(state: SupportState):
    prompt = f"""
    You are a support triage assistant. 
    Read this email and classify it as exactly one of the following:
    - billing
    - technical
    - general

    Email: {state["cleaned_text"]}

    Respond with only one word: billing, technical, or general.
    """
    predicted_category = call_llm(prompt).strip().lower()
    if predicted_category not in {"billing", "technical", "general"}:
        predicted_category = "general"
    return {"category": predicted_category}

def route_next(state: SupportState) :
    c = state["category"]
    if "bill" in c:
        return "Billing Issue"
    elif "tech" in c:
        return "Technical Issue"
    else:
        return "Unclear Issue"

def billing_node(state):
    return {"response": "Your billing issue has been forwarded to our accounts team."}

def tech_node(state):
    return {"response": "Our technical team will review your issue shortly."}

def clarify_node(state):
    return {"response": "Could you please provide more details about your query?"}

def summarize_interaction(state):
    summary = call_llm(f"""
    Summarize this support interaction in one sentence:
    Email: {state["email_text"]}
    Category: {state["category"]}
    Response: {state["response"]}
    """)
    return {"summary": summary}

graph_builder = StateGraph(SupportState)

graph_builder.add_node("preprocess", preprocess_email)
graph_builder.add_node("categorize", categorize_email)
graph_builder.add_node("billing_node", billing_node)
graph_builder.add_node("tech_node", tech_node)
graph_builder.add_node("clarify_node", clarify_node)
graph_builder.add_node("summarize", summarize_interaction)


graph_builder.add_edge(START, "preprocess")
graph_builder.add_edge("preprocess", "categorize")

graph_builder.add_conditional_edges("categorize", route_next,
                                    {
                                        "Billing Issue": "billing_node",
                                        "Technical Issue": "tech_node",
                                        "Unclear Issue": "clarify_node"
                                    })

graph_builder.add_edge("billing_node", "summarize")
graph_builder.add_edge("tech_node", "summarize")
graph_builder.add_edge("clarify_node", "summarize")
graph_builder.add_edge("summarize", END)

graph = graph_builder.compile()

with open("email_routing.png", "wb") as f:
    f.write(graph.get_graph().draw_mermaid_png())

emails = [
    "I was charged twice on my invoice.",
    "There's a bug in your app that crashes on login.",
    "What is your pricing policy?",
]

for email in emails:
    print("\nInput:", email)
    final_state = graph.invoke({"email_text": email})
    print("Response:", final_state["response"])
    print("Summary:", final_state["summary"])
