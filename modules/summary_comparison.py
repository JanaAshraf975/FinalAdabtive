
import json
from pathlib import Path

from rag import answer, build_prompt, SYSTEM
from llm import ask_llm, GENERATOR_MODEL, JUDGE_MODEL


# =========================
# CONFIG
# =========================

DATASET_PATH = "../evaluation/eval2_dataset.json"
OUTPUT_PATH = "../evaluation/summary_comparison_results.json"

K = 5
GENERATOR_MAX_TOKENS = 800
JUDGE_MAX_TOKENS = 500

METRICS = [
    "factual_correctness",
    "faithfulness",
    "answer_relevance",
    "citation_compliance",
]


# =========================
# HELPERS
# =========================

def get_ground_truth(item):
    """Support different ground-truth field names."""
    possible_keys = [
        "expected_answer",
        "ground_truth",
        "answer",
    ]

    for key in possible_keys:
        value = item.get(key)
        if value:
            return value

    raise KeyError(
        f"No ground-truth field found. "
        f"Expected one of: {possible_keys}"
    )


def extract_texts(items):
    """
    Convert a list of strings or dictionaries into a list of texts.
    """
    texts = []

    for item in items or []:
        if isinstance(item, dict):
            text = item.get("text", "")
        else:
            text = str(item)

        if text and text.strip():
            texts.append(text.strip())

    return texts


def parse_json_response(result):
    """Parse JSON returned by the judge LLM."""
    if isinstance(result, dict):
        return result

    result = str(result).strip()

    # Remove Markdown code fences if present.
    if result.startswith("```"):
        lines = result.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]

        result = "\n".join(lines).strip()

    return json.loads(result)


# =========================
# LLM JUDGE
# =========================

def judge_answer(
    question,
    chunks,
    summaries,
    response,
    ground_truth,
):
    """
    Evaluate one generated answer.

    Scores:
        1 = Very poor
        2 = Poor
        3 = متوسط
        4 = Good
        5 = Excellent
    """

    chunk_context = "\n\n".join(
        f"[Chunk {i}]\n{text}"
        for i, text in enumerate(chunks, start=1)
    )

    summary_context = "\n\n".join(
        f"[Summary {i}]\n{text}"
        for i, text in enumerate(summaries, start=1)
    )

    if not summary_context:
        summary_context = "No PDF summaries were provided."

    prompt = f"""
You are an impartial evaluator for a Retrieval-Augmented Generation system.

Evaluate the generated answer using the question, ground-truth answer,
original retrieved chunks, and PDF summaries when available.

QUESTION:
{question}

GROUND-TRUTH ANSWER:
{ground_truth}

ORIGINAL RETRIEVED CHUNKS:
{chunk_context}

PDF SUMMARIES:
{summary_context}

GENERATED ANSWER:
{response}

Evaluate the answer using these four metrics:

1. factual_correctness:
How factually correct is the answer compared with the ground-truth answer?

2. faithfulness:
Does the answer stay faithful to the provided retrieved context?
Penalize unsupported claims or hallucinations.

3. answer_relevance:
Does the answer directly and completely address the question?

4. citation_compliance:
Does the answer correctly support its claims using the provided context
and citations, if citations are expected by the system?

Give each metric an integer score from 1 to 5:

1 = Very poor
2 = Poor
3 = متوسط
4 = Good
5 = Excellent

IMPORTANT:
- Be objective and consistent.
- Do not reward an answer just because it is longer.
- Do not assume information that is not in the provided context.
- Evaluate the answer itself, not the quality of the retrieval process.
- Return ONLY valid JSON.
- Every score must be an integer between 1 and 5.

Required JSON format:
{{
    "factual_correctness": 1,
    "faithfulness": 1,
    "answer_relevance": 1,
    "citation_compliance": 1
}}
"""

    result = ask_llm(
        prompt,
        model=JUDGE_MODEL,
        temperature=0,
        json_mode=True,
        max_tokens=JUDGE_MAX_TOKENS,
    )

    scores = parse_json_response(result)

    # Validate judge output.
    validated_scores = {}

    for metric in METRICS:
        value = scores.get(metric)

        if isinstance(value, bool):
            raise ValueError(
                f"Invalid boolean score for {metric}: {value}"
            )

        value = int(value)

        if value < 1 or value > 5:
            raise ValueError(
                f"Score for {metric} must be between 1 and 5. "
                f"Received: {value}"
            )

        validated_scores[metric] = value

    return validated_scores


# =========================
# GENERATE ANSWERS
# =========================

def generate_answer(question, chunks, summaries):
    """
    Generate an answer using the same model and settings
    for both baseline and summary-augmented versions.
    """

    prompt = build_prompt(
        question,
        chunks,
        summaries=summaries,
    )

    response = ask_llm(
        prompt,
        model=GENERATOR_MODEL,
        system=SYSTEM,
        temperature=0,
        max_tokens=GENERATOR_MAX_TOKENS,
    )

    return response


# =========================
# EVALUATION
# =========================

def run_evaluation():

    dataset_path = Path(DATASET_PATH)

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    baseline_scores = []
    summary_scores = []

    successful_questions = 0
    skipped_questions = 0
    failed_questions = 0

    question_results = []

    total = len(dataset)

    print(f"Total questions: {total}")
    print("=" * 70)

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        ground_truth = get_ground_truth(item)

        print(f"\nQuestion {index}/{total}")
        print(f"Question: {question}")

        try:
            # ---------------------------------
            # 1. Retrieve chunks and summaries
            # ---------------------------------

            retrieval_result = answer(
                question,
                k=K,
                history=[],
                conversation_summary="",
            )

            route = retrieval_result.get("route")

            # This experiment is intended for normal search questions.
            if route != "search":
                print(f"Skipped: unexpected route = {route}")
                skipped_questions += 1
                continue

            chunks = extract_texts(
                retrieval_result.get("contexts", [])
            )

            summaries = extract_texts(
                retrieval_result.get("summaries", [])
            )

            if not chunks:
                print("Skipped: no retrieved chunks.")
                skipped_questions += 1
                continue

            if not summaries:
                print("Skipped: no PDF summaries retrieved.")
                skipped_questions += 1
                continue

            print(f"Retrieved chunks: {len(chunks)}")
            print(f"Retrieved summaries: {len(summaries)}")

            # ---------------------------------
            # 2. Generate baseline answer
            # ---------------------------------

            baseline_response = generate_answer(
                question=question,
                chunks=chunks,
                summaries=[],
            )

            # ---------------------------------
            # 3. Generate summary-augmented answer
            # ---------------------------------

            summary_response = generate_answer(
                question=question,
                chunks=chunks,
                summaries=summaries,
            )

            # ---------------------------------
            # 4. Judge baseline answer
            # ---------------------------------

            baseline_eval = judge_answer(
                question=question,
                chunks=chunks,
                summaries=[],
                response=baseline_response,
                ground_truth=ground_truth,
            )

            # ---------------------------------
            # 5. Judge summary-augmented answer
            # ---------------------------------

            summary_eval = judge_answer(
                question=question,
                chunks=chunks,
                summaries=summaries,
                response=summary_response,
                ground_truth=ground_truth,
            )

            # ---------------------------------
            # 6. Save scores
            # ---------------------------------

            baseline_scores.append(baseline_eval)
            summary_scores.append(summary_eval)

            successful_questions += 1

            question_result = {
                "question": question,
                "ground_truth": ground_truth,
                "route": route,
                "retrieved_chunks_count": len(chunks),
                "retrieved_summaries_count": len(summaries),

                "baseline": {
                    "response": baseline_response,
                    "scores": baseline_eval,
                },

                "summary_augmented": {
                    "response": summary_response,
                    "scores": summary_eval,
                },
            }

            question_results.append(question_result)

            print("\nBaseline scores:")
            print(json.dumps(baseline_eval, indent=4))

            print("\nSummary-augmented scores:")
            print(json.dumps(summary_eval, indent=4))

        except Exception as error:
            print(f"Error evaluating question {index}: {error}")
            failed_questions += 1
            continue

    # =========================
    # FINAL RESULTS
    # =========================

    def calculate_average(scores, metric):
        if not scores:
            return None

        return round(
            sum(item[metric] for item in scores) / len(scores),
            3,
        )

    baseline_averages = {
        metric: calculate_average(baseline_scores, metric)
        for metric in METRICS
    }

    summary_averages = {
        metric: calculate_average(summary_scores, metric)
        for metric in METRICS
    }

    improvements = {}

    for metric in METRICS:
        baseline_value = baseline_averages[metric]
        summary_value = summary_averages[metric]

        if baseline_value is None or summary_value is None:
            improvements[metric] = None
        else:
            improvements[metric] = round(
                summary_value - baseline_value,
                3,
            )

    report = {
        "configuration": {
            "dataset": DATASET_PATH,
            "k": K,
            "generator_model": GENERATOR_MODEL,
            "judge_model": JUDGE_MODEL,
            "score_range": "1-5",
        },

        "statistics": {
            "total_questions": total,
            "successful_questions": successful_questions,
            "skipped_questions": skipped_questions,
            "failed_questions": failed_questions,
        },

        "baseline_averages": baseline_averages,

        "summary_augmented_averages": summary_averages,

        "improvements": improvements,

        "question_results": question_results,
    }

    # Save the report.
    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Print final comparison.
    print("\n" + "=" * 70)
    print("FINAL EVALUATION RESULTS")
    print("=" * 70)

    print(f"Total questions: {total}")
    print(f"Successful: {successful_questions}")
    print(f"Skipped: {skipped_questions}")
    print(f"Failed: {failed_questions}")

    print("\nMetric comparison:")
    print(
        f"{'Metric':<25}"
        f"{'Baseline':<15}"
        f"{'With Summary':<17}"
        f"{'Difference':<12}"
    )

    print("-" * 70)

    for metric in METRICS:
        baseline_value = baseline_averages[metric]
        summary_value = summary_averages[metric]
        improvement = improvements[metric]

        print(
            f"{metric:<25}"
            f"{str(baseline_value):<15}"
            f"{str(summary_value):<17}"
            f"{str(improvement):<12}"
        )

    print("\nReport saved to:")
    print(output_path.resolve())


if __name__ == "__main__":
    run_evaluation()
