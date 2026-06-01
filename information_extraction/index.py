import json
import logging
import asyncio
import time
from time import time as now
from collections import defaultdict
from typing import List, Dict
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio  # 支持 async 进度条

# --------- 自定义模块导入 ---------
from bubblerag.llm.base import BaseLLM
from bubblerag.embedding.base import BaseEmbedding
from bubblerag.storage.milvus import MilvusVectorStorage
from bubblerag.storage.base import Entity, Relation, Triple, Chunk
from prompt.ie import GET_ENTITIES, GET_TRIPLETS, GET_FIX_FORMAT
from bubblerag.utils import compute_mdhash_id, get_text_inside_tag

# ------------------ 日志配置 ------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ===============================================================
# ------------------ Extraction APIs -----------------------------
# ===============================================================

async def get_entities(
    text: str,
    chunk_id: str,
    sem: asyncio.Semaphore,
    llm: BaseLLM,
    retries: int = 3,
) -> List[Entity]:
    """调用 LLM 抽取实体，带异常恢复与补救 prompt"""
    last_llm_output = ""
    last_exception = ""
    use_fix_prompt = False

    async with sem:
        for attempt in range(1, retries + 1):
            try:
                # 构造 prompt
                if use_fix_prompt:
                    prompt = GET_FIX_FORMAT.format(
                        tag="entities",
                        original_input=GET_ENTITIES.format(text=text),
                        original_output=last_llm_output,
                        error_message=last_exception
                    )
                else:
                    prompt = GET_ENTITIES.format(text=text)

                llm_output = await asyncio.to_thread(llm.predict, prompt)

                entity_results = get_text_inside_tag(llm_output, "entities")
                if not entity_results:
                    raise ValueError("LLM output missing <entities> tag")

                entities_json = json.loads(entity_results[0])
                
                final_entities = []
                for e in entities_json:
                    if isinstance(e, str) and e:
                        final_entities.append(Entity(name=e, description="", chunks_id=[chunk_id]))
                
                return final_entities

            except Exception as e:
                last_llm_output, last_exception, use_fix_prompt = llm_output if 'llm_output' in locals() else "", str(e), True
                logger.error(f"[Entities] Failed chunk {chunk_id}, attempt {attempt}/{retries}: {e}")
                if attempt == retries:
                    return []
                await asyncio.sleep(2 ** attempt)


async def extract_triplets(
    chunk: str,
    entities: List[Entity],
    sem: asyncio.Semaphore,
    llm: BaseLLM,
    retries: int = 3,
) -> List[Triple]:
    """调用 LLM 抽取三元组"""
    last_llm_output = ""
    last_exception = ""
    use_fix_prompt = False

    async with sem:
        for attempt in range(1, retries + 1):
            try:
                entity_names = [e.name for e in entities]
                if use_fix_prompt:
                    prompt = GET_FIX_FORMAT.format(
                        tag="triples",
                        original_input=GET_TRIPLETS.format(text=chunk, entity=entity_names),
                        original_output=last_llm_output,
                        error_message=last_exception
                    )
                else:
                    prompt = GET_TRIPLETS.format(text=chunk, entity=entity_names)

                llm_output = await asyncio.to_thread(llm.predict, prompt)

                triplet_results = get_text_inside_tag(llm_output, "triples")
                if not triplet_results:
                    raise ValueError("LLM output missing <triples> tag")

                triplets_json = json.loads(triplet_results[0])
                output_triples = []
                for t in triplets_json:
                    if isinstance(t, list) and len(t) >= 2:
                        head = t[0]
                        predicate = t[1]
                        tail = t[2] if len(t) >= 3 else ""
                        output_triples.append(Triple(head=str(head), relation=str(head) + " " + str(predicate) + " " + str(tail), tail=str(tail)))
                return output_triples

            except Exception as e:
                last_llm_output, last_exception, use_fix_prompt = llm_output if 'llm_output' in locals() else "", str(e), True
                logger.error(f"[Triplets] Failed, attempt {attempt}/{retries}: {e}")
                if attempt == retries:
                    return []
                await asyncio.sleep(2 ** attempt)


# ===============================================================
# ------------------ Entity Utils -------------------------------
# ===============================================================

def merge_entities(entities: List[Entity]) -> List[Entity]:
    """
    合并同名实体，只合并 chunk_id。
    默认保留第一个遇到的实体的 description。
    """
    merged: Dict[str, Entity] = {}
    
    for ent in entities:
        if isinstance(ent.name, str) and ent.name:
            entity_name = ent.name
        else:
            continue
        if entity_name not in merged:
            ent.chunks_id = list(set(ent.chunks_id or []))
            merged[entity_name] = ent
        else:
            m = merged[entity_name]
            current_ids = set(m.chunks_id or [])
            new_ids = set(ent.chunks_id or [])
            m.chunks_id = list(current_ids.union(new_ids))
    return list(merged.values())


def build_chunk_entity_index(entities: List[Entity]) -> Dict[str, List[Entity]]:
    """
    Build chunk_id -> entities index to avoid scanning all entities for every chunk.
    """
    chunk_to_entities: Dict[str, List[Entity]] = defaultdict(list)

    for entity in entities:
        for chunk_id in entity.chunks_id or []:
            chunk_to_entities[str(chunk_id)].append(entity)

    return dict(chunk_to_entities)


# ===============================================================
# ------------------ 批量 embedding 工具 ------------------------
# ===============================================================

def embed_texts_in_batches(
    texts: List[str],
    desc: str,
    embedding: BaseEmbedding,
    batch_size: int = 16,
) -> List[List[float]]:
    """批量调用 embed_batch，带重试与进度条"""
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i:i + batch_size]
        for attempt in range(1, 4):  # 重试3次
            try:
                batch_embeddings = embedding.embed_batch(batch)
                all_embeddings.extend(batch_embeddings)
                break
            except Exception as e:
                logger.warning(f"[Embedding] Batch {i // batch_size} failed (attempt {attempt}/3): {e}")
                if attempt == 3:
                    all_embeddings.extend([None] * len(batch))
                else:
                    time.sleep(2 ** attempt)  # ✅ 同步sleep
    # 过滤 None 向量
    return [v for v in all_embeddings if v is not None]


# ===============================================================
# ------------------ 主流程逻辑 --------------------------------
# ===============================================================

async def build_knowledge_index(
    dataset_path: str,
    vector_storage: MilvusVectorStorage,
    llm: BaseLLM,
    embedding: BaseEmbedding,
    batch_size: int = 16,
    max_concurrency: int = 5,
    corpus_limit: int = 0,
) -> Dict[str, float]:
    # 载入数据
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if corpus_limit > 0:
        dataset = dataset[:corpus_limit]
    logger.info(f"Loaded dataset with {len(dataset)} items from {dataset_path}")

    start = now()

    # 1️⃣ Chunk + 向量
    chunks_texts = [f"{item['title']}\n{item['text']}" for item in dataset]
    chunk_ids = [compute_mdhash_id(chunk, prefix="chunk-") for chunk in chunks_texts]

    logger.info("Embedding all chunks in batches...")
    chunks_embeddings = embed_texts_in_batches(
        chunks_texts,
        desc="Embedding Chunks",
        embedding=embedding,
        batch_size=batch_size,
    )

    chunks = [
        Chunk(chunk_id=cid, text=txt, vector=embd)
        for cid, txt, embd in zip(chunk_ids, chunks_texts, chunks_embeddings)
    ]

    vector_storage.insert_chunks(chunks)
    logger.info(f"Inserted {len(chunks)} chunks")

    # 2️⃣ 并发抽取实体
    sem = asyncio.Semaphore(max_concurrency)
    entity_tasks = [
        get_entities(chunk_text, chunk_id, sem, llm)
        for chunk_text, chunk_id in zip(chunks_texts, chunk_ids)
    ]
    raw_entities_nested = await tqdm_asyncio.gather(*entity_tasks, desc="Extracting entities")
    raw_entities = [e for ents in raw_entities_nested for e in ents]
    logger.info(f"Extracted raw entities: {len(raw_entities)}")

    merged_entities = merge_entities(raw_entities)
    logger.info(f"Merged unique entities: {len(merged_entities)}")

    # 3️⃣ 批量计算实体向量并写入
    entity_texts = [e.name for e in merged_entities]
    entity_embeddings = embed_texts_in_batches(
        entity_texts,
        desc="Embedding Entities",
        embedding=embedding,
        batch_size=batch_size,
    )

    for entity, vec in zip(merged_entities, entity_embeddings):
        if vec is not None:
            entity.vector = vec
            vector_storage.insert_entity(entity)

    # 4️⃣ 并发抽取三元组
    chunk_to_entities = build_chunk_entity_index(merged_entities)
    triplet_tasks = [
        extract_triplets(chunk, chunk_to_entities.get(chunk_id, []), sem, llm)
        for chunk, chunk_id in zip(chunks_texts, chunk_ids)
    ]
    triplets_nested = await tqdm_asyncio.gather(*triplet_tasks, desc="Extracting triplets")
    all_triplets = [t for ts in triplets_nested for t in ts if ts]
    logger.info(f"Extracted {len(all_triplets)} triplets")

    # 5️⃣ 计算关系向量并写入（去重）
    unique_relations = list({t.relation for t in all_triplets if t.relation})
    relation_embeddings = embed_texts_in_batches(
        unique_relations,
        desc="Embedding Relations",
        embedding=embedding,
        batch_size=batch_size,
    )
    relation_map = {r: v for r, v in zip(unique_relations, relation_embeddings) if v is not None}

    for rel_name, rel_vec in relation_map.items():
        vector_storage.insert_relation(Relation(name=rel_name, vector=rel_vec))

    for t in tqdm(all_triplets, desc="Inserting Triplets"):
        vector_storage.insert_triple(t)

    elapsed = now() - start
    logger.info(
        f"Inserted entities: {len(merged_entities)}, relations: {len(unique_relations)}, "
        f"triples: {len(all_triplets)} | Elapsed: {elapsed:.2f}s"
    )
    return {
        "chunks": len(chunks),
        "entities": len(merged_entities),
        "relations": len(unique_relations),
        "triples": len(all_triplets),
        "elapsed": elapsed,
    }
