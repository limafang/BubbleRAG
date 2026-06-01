import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from bubblerag.api import (
    BubbleRAG,
    DEFAULT_EMB_BASE_URL,
    DEFAULT_EMB_MODEL_NAME,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL_NAME,
)
from bubblerag.bubble import BubbleRAGConfig


DEFAULT_RETRIEVAL_CONFIG = {
    "top_k_kycandidate": 8,
    "subgraph_hop_count": 6,
    "dijkstra_max_steps": 10,
    "node_min_weight": 0.01,
    "node_default_weight": 1.0,
    "completeness_penalty_factor": 1,
    "top_k_trees": 2,
    "bfs_step": 6,
    "bfs_min_k": 2,
    "wheather_use_llm_bfs": True,
    "use_anchor_specialization": True,
    "use_schema_relaxation": True,
    "use_ceg_ranking": True,
}


def load_json_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    return data


def nested_get(data: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def choose(value: Any, data: Dict[str, Any], path: tuple[str, ...], default: Any = None) -> Any:
    if value not in (None, ""):
        return value
    return nested_get(data, *path, default=default)


def build_retrieval_config(config_data: Dict[str, Any]) -> BubbleRAGConfig:
    raw = dict(DEFAULT_RETRIEVAL_CONFIG)
    raw.update(config_data.get("retrieval_config", {}))
    return BubbleRAGConfig(**raw)


def build_retrieval_config_dict(config_data: Dict[str, Any]) -> Dict[str, Any]:
    return asdict(build_retrieval_config(config_data))


def make_run_id() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def timestamped_output_file(output_file: str, run_id: str, label: str = "") -> str:
    path = Path(output_file)
    suffix = path.suffix or ".json"
    parts = [path.stem]
    if label and label != "full":
        parts.append(label)
    parts.append(run_id)
    return str(path.with_name(".".join(parts) + suffix))


def require_api_keys() -> tuple[str, str]:
    llm_api_key = os.environ.get("LLM_API_KEY", "")
    emb_api_key = os.environ.get("EMB_API_KEY", "")
    missing = []
    if not llm_api_key:
        missing.append("LLM_API_KEY")
    if not emb_api_key:
        missing.append("EMB_API_KEY")
    if missing:
        raise ValueError(f"Missing required environment variable(s): {', '.join(missing)}")
    return llm_api_key, emb_api_key


def create_rag(working_dir: str, config_data: Dict[str, Any]) -> BubbleRAG:
    llm_api_key, emb_api_key = require_api_keys()
    return BubbleRAG.from_openai(
        working_dir=working_dir,
        llm_api_key=llm_api_key,
        embedding_api_key=emb_api_key,
        llm_model_name=os.environ.get(
            "LLM_MODEL_NAME",
            nested_get(config_data, "models", "llm_model_name", default=DEFAULT_LLM_MODEL_NAME),
        ),
        llm_base_url=os.environ.get(
            "LLM_BASE_URL",
            nested_get(config_data, "models", "llm_base_url", default=DEFAULT_LLM_BASE_URL),
        ),
        embedding_model_name=os.environ.get(
            "EMB_MODEL_NAME",
            nested_get(config_data, "models", "embedding_model_name", default=DEFAULT_EMB_MODEL_NAME),
        ),
        embedding_base_url=os.environ.get(
            "EMB_BASE_URL",
            nested_get(config_data, "models", "embedding_base_url", default=DEFAULT_EMB_BASE_URL),
        ),
        config=build_retrieval_config(config_data),
    )


def save_json(path: str, data: Any):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
