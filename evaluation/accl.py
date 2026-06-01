import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from evaluation.qa_eval import accl_score
from bubblerag.llm import OpenAILLM


def parse_args():
    parser = argparse.ArgumentParser(description="Add LLM-based ACCL scores to an evaluation result file.")
    parser.add_argument("--input-file", required=True, help="Input evaluation JSON file.")
    parser.add_argument("--output-file", required=True, help="Output JSON file with ACCL scores.")
    parser.add_argument("--max-workers", type=int, default=8, help="Number of parallel LLM scoring calls.")
    return parser.parse_args()


def require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def main():
    args = parse_args()
    llm = OpenAILLM(
        model_name=require_env("LLM_MODEL_NAME"),
        api_key=require_env("LLM_API_KEY"),
        base_url=require_env("LLM_BASE_URL"),
    )

    with open(args.input_file, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "results" in payload:
        records = payload["results"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError("Input JSON must be a result list or an object containing a 'results' list.")

    def compute_accl(item):
        question = item.get("question", "")
        ground_truth = item.get("ground_truth", "")
        prediction = item.get("answer", "")
        item["accl"] = accl_score(question, ground_truth, prediction, llm)
        return item

    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [executor.submit(compute_accl, item) for item in records]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Calculating ACCL"):
            results.append(future.result())

    if isinstance(payload, dict) and "results" in payload:
        payload["results"] = results
        output_payload = payload
    else:
        output_payload = results

    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved ACCL results to {args.output_file}")


if __name__ == "__main__":
    main()
