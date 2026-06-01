import argparse
import json

from scripts.common import choose, create_rag, load_json_config


def parse_args():
    parser = argparse.ArgumentParser(description="Build a BubbleRAG KG/vector index.")
    parser.add_argument("--config", default="", help="Optional JSON config file.")
    parser.add_argument("--corpus-file", default="", help="Corpus JSON file.")
    parser.add_argument("--working-dir", default="", help="Milvus Lite working directory.")
    parser.add_argument("--batch-size", type=int, default=None, help="Embedding batch size.")
    parser.add_argument("--max-concurrency", type=int, default=None, help="LLM extraction concurrency.")
    parser.add_argument("--corpus-limit", type=int, default=None, help="Limit corpus items; 0 means all.")
    return parser.parse_args()


def main():
    args = parse_args()
    config_data = load_json_config(args.config)

    corpus_file = choose(args.corpus_file, config_data, ("paths", "corpus_file"))
    working_dir = choose(args.working_dir, config_data, ("paths", "working_dir"), "runs/default/kg")
    batch_size = choose(args.batch_size, config_data, ("runtime", "batch_size"), 16)
    max_concurrency = choose(args.max_concurrency, config_data, ("runtime", "max_concurrency"), 5)
    corpus_limit = choose(args.corpus_limit, config_data, ("runtime", "corpus_limit"), 0)

    if not corpus_file:
        raise ValueError("Missing corpus file. Pass --corpus-file or set paths.corpus_file in config.")

    rag = create_rag(working_dir=working_dir, config_data=config_data)
    summary = rag.insert(
        corpus_file=corpus_file,
        batch_size=int(batch_size),
        max_concurrency=int(max_concurrency),
        corpus_limit=int(corpus_limit),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
