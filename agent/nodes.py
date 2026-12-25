from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from agent.schemas import CriticVerdict, QueryPlan
from agent.state import AnalystState

load_dotenv()

fast_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
strong_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

def planner_node(state: AnalystState) -> dict:
    planner = fast_llm.with_structured_output(QueryPlan)
    prompt = (
        "You are a financial research planner. Break the user's question into "
        "tickers, fiscal years, and whether SQL (numbers) and/or RAG (10-K commentary) are needed.\n\n"
        f"User Question: {state['user_query']}"
    )
    plan = planner.invoke(prompt)
    return {"plan": plan.model_dump()}


def critic_node(state: AnalystState) -> dict:
    critic = strong_llm.with_structured_output(CriticVerdict)
    prompt = (
        "You are a strict financial fact-checker. Verify the draft answer against ONLY the provided "
        "SQL results, Python output, and RAG chunks. Reject if any number is invented or lacks evidence.\n\n"
        f"SQL Results: {state.get('sql_results')}\n"
        f"Python Output: {state.get('python_output')}\n"
        f"RAG Chunks: {state.get('rag_chunks')}\n"
        f"Draft Answer: {state.get('draft_answer')}"
    )
    verdict = critic.invoke(prompt)
    return {
        "critic_verdict": verdict.model_dump(),
        "retry_count": state.get("retry_count", 0) + (0 if verdict.is_verified else 1),
    }