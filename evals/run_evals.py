import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from agent.graph import app

load_dotenv()

judge_model = GeminiModel(
    model="gemini-3.5-flash-lite",
    api_key=os.environ["GEMINI_API_KEY"],
)

faithfulness = FaithfulnessMetric(
    threshold=0.7, model=judge_model, include_reason=True, async_mode=False
)
relevancy = AnswerRelevancyMetric(
    threshold=0.7, model=judge_model, include_reason=True, async_mode=False
)

numerical_accuracy = GEval(
    name="Financial Numerical Accuracy",
    evaluation_steps=[
        "Extract every dollar figure, percentage, margin, and fiscal period mentioned in the actual output.",
        "Compare each extracted number against the SQL results, Live Market Data, and 10-K chunks provided in the retrieval context.",
        "Penalize heavily if any number is invented, misattributed to the wrong company/quarter, or contradicts the SQL output.",
        "If the query is out-of-scope (e.g., unsupported ticker) and the output properly abstains without inventing numbers, award full marks.",
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.RETRIEVAL_CONTEXT,
    ],
    model=judge_model,
    threshold=0.7,
    async_mode=False,
)


def build_context(res: dict) -> list[str]:
    context = []
    if res.get("sql_results"):
        context.append(f"SQL Results: {json.dumps(res['sql_results'])}")
    if res.get("python_output"):
        context.append(f"Python Output: {res['python_output']}")
    if res.get("market_data"):
        context.append(f"Live Market Data: {json.dumps(res['market_data'])}")
    for chunk in res.get("rag_chunks") or []:
        context.append(str(chunk))
    return context or ["No external data retrieved."]


def run_evaluation():
    langfuse = get_client()
    dataset_path = Path("evals/golden_dataset.json")
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))

    metrics = [faithfulness, relevancy, numerical_accuracy]

    for item in cases:
        print(f"\n--- Running [{item['id']}] ({item['category']}) ---")
        handler = CallbackHandler()

        res = app.invoke(
            {"user_query": item["query"], "chat_history": [], "retry_count": 0},
            config={
                "callbacks": [handler],
                "run_name": f"eval-{item['id']}",
                "tags": ["deepeval", item["category"]],
            },
        )

        trace_id = handler.last_trace_id
        answer = res.get("draft_answer") or ""
        context = build_context(res)

        test_case = LLMTestCase(
            input=item["query"],
            actual_output=answer,
            expected_output=item["expected_behavior"],
            retrieval_context=context,
        )

        if trace_id:
            langfuse.create_score(
                trace_id=trace_id,
                name="critic_retries",
                value=float(res.get("retry_count", 0)),
            )

        for metric in metrics:
            metric_name = getattr(metric, "name", metric.__class__.__name__)
            for attempt in range(3):
                try:
                    metric.measure(test_case)
                    break
                except Exception as e:
                    err = str(e)
                    if ("503" in err or "429" in err or "RESOURCE_EXHAUSTED" in err) and attempt < 2:
                        wait = 15 * (attempt + 1) if "429" in err else 5 * (attempt + 1)
                        print(f"  [Rate limit/503 on {metric_name}, retrying in {wait}s...]")
                        time.sleep(wait)
                    else:
                        raise
            print(f"  {metric_name}: {metric.score:.2f} | Pass: {metric.is_successful()}")
            time.sleep(5)
            if trace_id:
                langfuse.create_score(
                    trace_id=trace_id,
                    name=metric_name,
                    value=float(metric.score),
                    comment=metric.reason,
                )

    langfuse.flush()
    langfuse.shutdown()
    print("\nEvaluation complete! Check your LangFuse Dashboard -> Scores.")


if __name__ == "__main__":
    run_evaluation()