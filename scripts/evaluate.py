import argparse
import json
import os
from datetime import datetime
from time import time
from typing import Any, Dict, Optional

from evaluation.qa_eval import calculate_metrics
from scripts.common import (
    build_retrieval_config_dict,
    choose,
    create_rag,
    load_json_config,
    make_run_id,
    nested_get,
    save_json,
    timestamped_output_file,
)
from bubblerag.api import (
    BubbleRAG,
    DEFAULT_EMB_BASE_URL,
    DEFAULT_EMB_MODEL_NAME,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL_NAME,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate BubbleRAG on a QA JSON file.")
    parser.add_argument("--config", default="", help="Optional JSON config file.")
    parser.add_argument("--working-dir", default="", help="Milvus Lite working directory.")
    parser.add_argument("--qa-file", default="", help="QA dataset JSON file.")
    parser.add_argument("--output-file", default="", help="Output JSON file.")
    parser.add_argument("--limit", type=int, default=None, help="Limit examples; 0 means all.")
    parser.add_argument("--mode", default="", choices=["", "default", "2wiki"], help="Answer prompt mode.")
    return parser.parse_args()


def run_evaluation(
    rag: BubbleRAG,
    qa_file: str,
    output_file: str,
    mode: str = "default",
    limit: int = 0,
    metadata: Optional[Dict[str, Any]] = None,
):
    with open(qa_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if limit > 0:
        data = data[:limit]

    results = []
    total = len(data)
    record_metadata = metadata.get("record_fields", {}) if metadata else {}
    started_at = datetime.now().astimezone().isoformat()
    start_time = time()

    if metadata:
        print("=== BubbleRAG Evaluation Metadata ===")
        print(json.dumps(metadata, ensure_ascii=False, indent=2))

    def output_payload(completed_examples: int):
        if not metadata:
            return results

        meta = dict(metadata)
        meta.pop("record_fields", None)
        meta.update({
            "started_at": started_at,
            "updated_at": datetime.now().astimezone().isoformat(),
            "elapsed_seconds": time() - start_time,
            "total_examples": total,
            "completed_examples": completed_examples,
            "completed": completed_examples == total,
        })
        return {
            "metadata": meta,
            "results": results,
        }

    for idx, item in enumerate(data, 1):
        question = item["question"]
        print(f"[{idx}/{total}] Processing: {question}")

        start = time()
        try:
            response = rag.query(question, mode=mode)
            elapsed = time() - start
            answer = response.get("answer", "")

            ground_truths = [item.get("answer", "N/A")]
            ground_truths.extend(item.get("answer_aliases", []))
            ground_truths = list(set(ground_truths))
            f1_scores = [calculate_metrics(gt, answer, "f1") for gt in ground_truths]

            record = {
                "question": question,
                "ground_truth": ground_truths,
                "thought": response.get("thought", ""),
                "answer": answer,
                "f1": max(f1_scores) if f1_scores else 0.0,
                "cost_time": elapsed,
            }
            record.update(record_metadata)
            results.append(record)
        except Exception as e:
            record = {
                "question": question,
                "ground_truth": item.get("answer", "N/A"),
                "error": str(e),
                "answer": "",
                "f1": 0.0,
                "cost_time": 0.0,
            }
            record.update(record_metadata)
            results.append(record)

        if idx % 5 == 0 or idx == total:
            save_json(output_file, output_payload(idx))
            print(f"Saved progress to {output_file} ({idx}/{total})")

    return results


def main():
    args = parse_args()
    run_id = make_run_id()
    config_data = load_json_config(args.config)

    working_dir = choose(args.working_dir, config_data, ("paths", "working_dir"), "runs/default/kg")
    qa_file = choose(args.qa_file, config_data, ("paths", "qa_file"))
    output_template = choose("", config_data, ("paths", "output_file"), "runs/default/results.json")
    output_file = choose(args.output_file, config_data, ("paths", "output_file"), "runs/default/results.json")
    mode = choose(args.mode, config_data, ("runtime", "mode"), "default")
    limit = choose(args.limit, config_data, ("runtime", "limit"), 0)
    if not args.output_file:
        output_file = timestamped_output_file(output_file, run_id)

    if not qa_file:
        raise ValueError("Missing QA file. Pass --qa-file or set paths.qa_file in config.")

    metadata = {
        "script": "scripts.evaluate",
        "run_id": run_id,
        "config": args.config,
        "models": {
            "llm_model_name": os.environ.get(
                "LLM_MODEL_NAME",
                nested_get(config_data, "models", "llm_model_name", default=DEFAULT_LLM_MODEL_NAME),
            ),
            "llm_base_url": os.environ.get(
                "LLM_BASE_URL",
                nested_get(config_data, "models", "llm_base_url", default=DEFAULT_LLM_BASE_URL),
            ),
            "embedding_model_name": os.environ.get(
                "EMB_MODEL_NAME",
                nested_get(config_data, "models", "embedding_model_name", default=DEFAULT_EMB_MODEL_NAME),
            ),
            "embedding_base_url": os.environ.get(
                "EMB_BASE_URL",
                nested_get(config_data, "models", "embedding_base_url", default=DEFAULT_EMB_BASE_URL),
            ),
        },
        "runtime_config": {
            "mode": mode,
            "limit": int(limit),
        },
        "retrieval_config": build_retrieval_config_dict(config_data),
        "qa_file": qa_file,
        "working_dir": working_dir,
        "output_template": output_template,
        "output_file": output_file,
        "record_fields": {
            "config": args.config,
            "run_id": run_id,
        },
    }

    rag = create_rag(working_dir=working_dir, config_data=config_data)
    run_evaluation(
        rag=rag,
        qa_file=qa_file,
        output_file=output_file,
        mode=mode,
        limit=int(limit),
        metadata=metadata,
    )


if __name__ == "__main__":
    main()
