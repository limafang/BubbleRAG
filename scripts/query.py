import argparse
import json

from scripts.common import choose, create_rag, load_json_config


def parse_args():
    parser = argparse.ArgumentParser(description="Query an existing BubbleRAG index.")
    parser.add_argument("--config", default="", help="Optional JSON config file.")
    parser.add_argument("--working-dir", default="", help="Milvus Lite working directory.")
    parser.add_argument("--question", required=True, help="Question to answer.")
    parser.add_argument("--mode", default="", choices=["", "default", "2wiki"], help="Answer prompt mode.")
    return parser.parse_args()


def main():
    args = parse_args()
    config_data = load_json_config(args.config)

    working_dir = choose(args.working_dir, config_data, ("paths", "working_dir"), "runs/default/kg")
    mode = choose(args.mode, config_data, ("runtime", "mode"), "default")

    rag = create_rag(working_dir=working_dir, config_data=config_data)
    result = rag.query(args.question, mode=mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
