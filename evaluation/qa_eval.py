import re
import argparse
from collections import Counter
from bubblerag.llm.base import BaseLLM
from prompt.eval import ACCL_PROMPT
import json
from bubblerag.utils import parse_code


def calculate_metrics(ground_truth: str, prediction: str, metric: str) -> float:
    if metric == "f1":
        return f1_score(ground_truth, prediction)
    elif metric == "accl":
        return accl_score(ground_truth, prediction)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        return re.sub(r'[^\w\s]', '', text)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(ground_truth: str, prediction: str) -> float:
    """Compute F1 score between a ground truth and a prediction (MRQA-style)."""
    if ground_truth is None or prediction is None:
        return 0.0

    gold_tokens = normalize_answer(ground_truth).split()
    pred_tokens = normalize_answer(prediction).split()

    if len(gold_tokens) == 0 or len(pred_tokens) == 0:
        return 0.0

    common = Counter(gold_tokens) & Counter(pred_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def accl_score(question: str, ground_truth: str, prediction: str, llm: BaseLLM) -> float:
    """Compute accuracy llm score between a ground truth and a prediction."""
    if ground_truth is None or prediction is None:
        return 0.0
    try:
        score_raw = llm.predict(ACCL_PROMPT.format(question=question,reference_answer=ground_truth,system_answer=prediction))
        score_json = parse_code(score_raw,"json")
        score_json = json.loads(score_json)
        score = score_json.get("score",None)
    except Exception as e:
        print(f"Error during LLM scoring: {e}")
        score = None
    return float(score) if score else 0.0