import argparse
import json
import os

from scripts.common import (
    build_retrieval_config_dict,
    choose,
    create_rag,
    load_json_config,
    make_run_id,
    nested_get,
    timestamped_output_file,
)
from scripts.evaluate import run_evaluation


ABLATION_OVERRIDES = {
    "full": {},
    "no-anchor-specialization": {"use_anchor_specialization": False},
    "no-schema-relaxation": {"use_schema_relaxation": False},
    "no-ceg-ranking": {"use_ceg_ranking": False},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run a reproducible BubbleRAG experiment.")
    parser.add_argument("--config", required=True, help="Reproduction JSON config file.")
    parser.add_argument("--skip-index", action="store_true", help="Skip index construction.")
    parser.add_argument("--corpus-limit", type=int, default=None, help="Override corpus limit; 0 means all.")
    parser.add_argument("--limit", type=int, default=None, help="Override evaluation limit; 0 means all.")
    parser.add_argument("--output-file", default="", help="Override evaluation output file.")
    parser.add_argument(
        "--ablation",
        choices=sorted(ABLATION_OVERRIDES),
        default="full",
        help="Run a BubbleRAG ablation setting.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_id = make_run_id()
    config_data = load_json_config(args.config)
    config_data.setdefault("retrieval_config", {}).update(ABLATION_OVERRIDES[args.ablation])

    corpus_file = choose("", config_data, ("paths", "corpus_file"))
    qa_file = choose("", config_data, ("paths", "qa_file"))
    working_dir = choose("", config_data, ("paths", "working_dir"), "runs/default/kg")
    output_template = choose("", config_data, ("paths", "output_file"), "runs/default/results.json")
    output_file = choose(args.output_file, config_data, ("paths", "output_file"), "runs/default/results.json")
    batch_size = choose(None, config_data, ("runtime", "batch_size"), 16)
    max_concurrency = choose(None, config_data, ("runtime", "max_concurrency"), 5)
    corpus_limit = args.corpus_limit if args.corpus_limit is not None else int(choose(None, config_data, ("runtime", "corpus_limit"), 0))
    mode = choose("", config_data, ("runtime", "mode"), "2wiki")
    limit = args.limit if args.limit is not None else int(choose(None, config_data, ("runtime", "limit"), 0))
    if not args.output_file:
        output_file = timestamped_output_file(output_file, run_id, args.ablation)

    model_config = {
        "llm_model_name": os.environ.get(
            "LLM_MODEL_NAME",
            nested_get(config_data, "models", "llm_model_name", default=""),
        ),
        "llm_base_url": os.environ.get(
            "LLM_BASE_URL",
            nested_get(config_data, "models", "llm_base_url", default=""),
        ),
        "embedding_model_name": os.environ.get(
            "EMB_MODEL_NAME",
            nested_get(config_data, "models", "embedding_model_name", default=""),
        ),
        "embedding_base_url": os.environ.get(
            "EMB_BASE_URL",
            nested_get(config_data, "models", "embedding_base_url", default=""),
        ),
    }
    runtime_config = {
        "batch_size": int(batch_size),
        "max_concurrency": int(max_concurrency),
        "corpus_limit": int(corpus_limit),
        "mode": mode,
        "limit": int(limit),
    }
    retrieval_config = build_retrieval_config_dict(config_data)

    run_metadata = {
        "script": "scripts.reproduce",
        "run_id": run_id,
        "config": args.config,
        "ablation": args.ablation,
        "ablation_overrides": ABLATION_OVERRIDES[args.ablation],
        "models": model_config,
        "runtime_config": runtime_config,
        "retrieval_config": retrieval_config,
        "skip_index": args.skip_index,
        "corpus_file": corpus_file,
        "qa_file": qa_file,
        "working_dir": working_dir,
        "output_template": output_template,
        "output_file": output_file,
        "corpus_limit": int(corpus_limit),
        "limit": int(limit),
        "mode": mode,
        "record_fields": {
            "ablation": args.ablation,
            "config": args.config,
        },
    }

    print("=== BubbleRAG Reproduction Run ===")
    print(json.dumps(run_metadata, ensure_ascii=False, indent=2))

    if not qa_file:
        raise ValueError("Missing paths.qa_file in reproduction config.")

    rag = create_rag(working_dir=working_dir, config_data=config_data)

    if not args.skip_index:
        if not corpus_file:
            raise ValueError("Missing paths.corpus_file in reproduction config.")
        summary = rag.insert(
            corpus_file=corpus_file,
            batch_size=int(batch_size),
            max_concurrency=int(max_concurrency),
            corpus_limit=int(corpus_limit),
        )
        run_metadata["index_summary"] = summary
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    run_evaluation(
        rag=rag,
        qa_file=qa_file,
        output_file=output_file,
        mode=mode,
        limit=limit,
        metadata=run_metadata,
    )


if __name__ == "__main__":
    main()
