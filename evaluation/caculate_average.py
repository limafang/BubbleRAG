import argparse
import json


def average_from_json(file_path, key):
    with open(file_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    data = payload["results"] if isinstance(payload, dict) and "results" in payload else payload

    if not isinstance(data, list):
        raise ValueError("JSON 文件内容必须是一个列表。")

    values = [item[key] for item in data if key in item and isinstance(item[key], (int, float))]

    if not values:
        raise ValueError(f"未找到包含键 '{key}' 的数值数据。")
    print(len(values))
    avg = sum(values) / len(values)
    return avg


def parse_args():
    parser = argparse.ArgumentParser(description="Compute the average value of a numeric result field.")
    parser.add_argument("--input-file", required=True, help="Input evaluation JSON file.")
    parser.add_argument("--key", required=True, help="Numeric field to average, e.g. f1 or accl.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    average = average_from_json(args.input_file, args.key)
    print(f"平均 {args.key}：{average}")
