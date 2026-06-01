from __future__ import annotations
from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass
from collections import deque
import logging
import networkx as nx
from pymilvus import MilvusClient, CollectionSchema, FieldSchema, DataType
from bubblerag.storage.base import Entity, Relation, Triple,Chunk, BaseVectorStorage
import concurrent.futures
import heapq
import json
import os

DEFAULT_HOP_COUNT = 2


@dataclass
class MilvusCollections:
    entity: str = "kg_entities"
    relation: str = "kg_relations"
    triple: str = "kg_triples"
    chunk: str = "text_chunks"


class MilvusVectorStorage(BaseVectorStorage):
    """Milvus Lite-backed storage for entities, relation instances, and triples.

    Notes:
    - Client initialization is lazy by default (avoid starting gRPC threads too early).
    - Query methods tolerate multiple pymilvus return formats.
    """

    def __init__(
        self,
        working_dir: str,
        embedding_dim: int = 4096,
        collections: Optional[MilvusCollections] = None,
        init_client: bool = True,  # allow caller to choose when to init client
    ):
        os.makedirs(working_dir, exist_ok=True)

        self.working_dir = working_dir
        self.embedding_dim = embedding_dim
        self.cols = collections or MilvusCollections()
        self.logger = logging.getLogger(__name__)
        self._client: Optional[MilvusClient] = None

        db_path = os.path.join(self.working_dir, "kg.db")
        self.logger.info(
            f"MilvusVectorStorage working dir: {self.working_dir}; db path: {db_path}"
        )

        # Allow lazy initialization to avoid gRPC threads being created
        if init_client:
            try:
                self._init_client(db_path)
                self.ensure_collections()
            except Exception:
                print(
                    "Failed to initialize Milvus client during __init__"
                )
                raise

    # ---------- Client management ----------
    def _init_client(self, db_path: str):
        """Initialize Milvus client if not already initialized."""
        if self._client is None:
            try:
                # create client (this may spawn gRPC threads)
                self._client = MilvusClient(db_path)
                self.logger.info("Successfully connected to Milvus database")
            except Exception:
                self.logger.exception("Failed to create MilvusClient")
                raise

    @property
    def client(self) -> MilvusClient:
        """Return initialized Milvus client, raising an informative error if not initialized."""
        if self._client is None:
            db_path = os.path.join(self.working_dir, "kg.db")
            self.logger.debug("Lazy initializing MilvusClient")
            self._init_client(db_path)
        return self._client

    # ---------- Collection management ----------
    def _has_collection(self, name: str) -> bool:
        """Check if a collection exists, compatible with different client versions."""
        try:
            # newer pymilvus has has_collection method
            return bool(self.client.has_collection(name))  # type: ignore[attr-defined]
        except Exception:
            try:
                # fall back to listing collections
                names = {
                    c.get("collection_name") for c in self.client.list_collections()
                }
                return name in names
            except Exception:
                self.logger.exception("Failed to determine if collection exists")
                return False

    def _create_collection(self, name: str, schema: Optional[CollectionSchema] = None):
        """Helper for creating entity/relation/triple collections."""
        try:
            # drop if existed to ensure a clean state (mirror original behavior)
            self.client.drop_collection(name, ignore_nonexist=True)
            if schema:
                self.client.create_collection(collection_name=name, schema=schema)
            else:
                self.client.create_collection(
                    collection_name=name,
                    dimension=self.embedding_dim,
                    auto_id=True,
                    enable_dynamic_field=True,
                )
            self.logger.info("Created collection %s", name)
        except Exception:
            self.logger.exception("Failed to create collection %s", name)
            raise

    def ensure_collections(self):
        """Ensure all required collections exist in the database."""
        try:
            if not self._has_collection(self.cols.entity):
                self.logger.info("Creating entity collection")
                self._create_collection(self.cols.entity)

            if not self._has_collection(self.cols.relation):
                self.logger.info("Creating relation collection")
                self._create_collection(self.cols.relation)

            if not self._has_collection(self.cols.triple):
                self.logger.info("Creating triple collection")
                fields = [
                    FieldSchema(
                        name="id", dtype=DataType.INT64, is_primary=True, auto_id=True
                    ),
                    FieldSchema(name="head", dtype=DataType.VARCHAR, max_length=500),
                    FieldSchema(
                        name="relation", dtype=DataType.VARCHAR, max_length=500
                    ),
                    FieldSchema(name="tail", dtype=DataType.VARCHAR, max_length=500),
                ]
                schema = CollectionSchema(fields, "Knowledge Graph Triples")
                self._create_collection(self.cols.triple, schema=schema)

            if not self._has_collection(self.cols.chunk):
                self.logger.info("Creating chunk collection")
                self._create_collection(self.cols.chunk)

            self.logger.info("All required collections are ready")
        except Exception:
            self.logger.exception("Failed while ensuring collections")
            raise

    # ---------- Insert APIs ----------
    def _merge_desc(self, old: Optional[str], new: Optional[str]) -> Optional[str]:
        """Merge two description strings, removing duplicates and empty parts."""
        parts = [
            p.strip()
            for text in (old, new)
            if text
            for p in text.split("\n")
            if p.strip()
        ]
        merged = list(dict.fromkeys(parts))  # de-duplicate while preserving order
        return "\n".join(merged) if merged else None

    def insert_entity(self, entity: Entity) -> None:
        try:
            # keep defensive: convert dataclass to dict but ensure keys expected by your client
            data = vars(entity) if not isinstance(entity, dict) else entity
            self.client.insert(collection_name=self.cols.entity, data=data)
            self.logger.debug("Inserted entity %s", data.get("name"))
        except Exception:
            self.logger.exception(
                "Failed to insert entity %s", getattr(entity, "name", None)
            )

    def insert_relation(self, relation: Relation) -> None:
        try:
            data = vars(relation) if not isinstance(relation, dict) else relation
            self.client.insert(collection_name=self.cols.relation, data=data)
            self.logger.debug("Inserted relation %s", data.get("name"))
        except Exception:
            self.logger.exception(
                "Failed to insert relation %s", getattr(relation, "name", None)
            )

    def insert_triple(self, triple: Triple) -> None:
        try:
            data = vars(triple) if not isinstance(triple, dict) else triple
            self.client.insert(collection_name=self.cols.triple, data=data)
            self.logger.debug(
                "Inserted triple %s - %s - %s",
                data.get("head"),
                data.get("relation"),
                data.get("tail"),
            )
        except Exception:
            self.logger.exception(
                "Failed to insert triple %s", getattr(triple, "relation", None)
            )

    def insert_chunk(self, chunk: Chunk):
        """Insert a single Chunk record into the chunk collection."""
        try:
            data = vars(chunk) if not isinstance(chunk, dict) else chunk
            self.client.insert(collection_name=self.cols.chunk, data=data)
            self.logger.debug("Inserted chunk %s", chunk.chunk_id)
        except Exception:
            self.logger.exception("Failed to insert chunk")

    def insert_chunks(self, chunks: List[Chunk], batch_size: int = 1000):
        """
        批量插入多个 Chunk 记录到 Milvus。
        支持自动分批、日志与错误容忍。
        """
        if not chunks:
            self.logger.warning("No chunks to insert.")
            return

        total = len(chunks)
        self.logger.info("Start inserting %d chunks in batches of %d...", total, batch_size)

        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            try:
                # 将对象转换成字典（Milvus 接口要求）
                batch_data = [vars(c) if not isinstance(c, dict) else c for c in batch]
                self.client.insert(collection_name=self.cols.chunk, data=batch_data)
                self.logger.debug("Inserted batch %d-%d / %d", i, min(i + batch_size, total), total)
            except Exception as e:
                self.logger.exception("Failed to insert chunk batch %d-%d: %s", i, i + batch_size, e)
                continue  # 不中断，继续后续批次

        self.logger.info("✅ Finished inserting %d chunks.", total)


    # ---------- Query APIs ----------
    def get_k_triple(self, k: int = 10) -> List[Triple]:
        try:
            results = self.client.query(
                collection_name=self.cols.triple,
                filter="",
                output_fields=["head", "relation", "tail"],
                limit=k,
            )
            return results or []
        except Exception:
            self.logger.exception("Failed to fetch triples")
            return []

    def _get_entity_metadata(self, entity_name: str) -> Optional[Entity]:
        try:
            results = self.client.query(
                collection_name=self.cols.entity,
                filter=f'name == "{entity_name}"',
                output_fields=["name", "description", "chunks_id"],
                limit=1,
            )
            if results:
                return Entity(
                    name=results[0]["name"],
                    description=results[0].get("description", ""),
                    chunks_id=results[0].get("chunks_id", []),
                    vector=results[0].get("vector"),
                )
        except Exception:
            self.logger.exception("Error fetching entity metadata")
        return None

    def _get_entities_metadata_bulk(self, entities: set[str]) -> dict[str, dict]:
        """
        批量获取实体的元数据，返回 {name: {"chunks_id": [...], "description": "..."}}
        """
        if not entities:
            return {}

        # 确保字符串加引号，避免 expr 报错
        quoted = ['"' + e.replace('"', '\\"') + '"' for e in entities]
        expr = f'name in [{", ".join(quoted)}]'

        try:
            results = self.client.query(
                collection_name=self.cols.entity,
                filter=expr,
                output_fields=["name", "chunks_id", "description"],
                limit=len(entities),
            )
        except Exception:
            self.logger.exception("Failed bulk metadata query")
            return {}

        metadata_map: dict[str, dict] = {}
        for res in results:
            name = res.get("name")
            if not name:
                continue
            metadata_map[name] = {
                "chunks_id": res.get("chunks_id", []),
                "description": res.get("description", ""),
            }

        return metadata_map

    def _query_triples(self, filter_expr: str, limit: int = 1000) -> list[dict]:
        try:
            return (
                self.client.query(
                    collection_name=self.cols.triple,
                    filter=filter_expr,
                    output_fields=["head", "relation", "tail"],
                    limit=limit,
                )
                or []
            )
        except Exception as e:
            print(f"Triple query failed: {e} | filter={filter_expr}")
            return []

    def query_similar_entity(
        self, query_vector: List[float], top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Return list of hits for entity search, or empty list on failure.

        Note: different pymilvus versions return either a nested list-of-lists or a flat list.
        We normalize to a flat list of hit-dicts.
        """
        try:
            raw = self.client.search(
                collection_name=self.cols.entity,
                data=[query_vector],
                limit=top_k,
                output_fields=["name", "description", "chunks_id"],
                search_params={"metric_type": "COSINE", "params": {}},
            )
            if not raw:
                return []
            # raw might be [[hit, ...]] or [hit, ...]
            if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list):
                return raw[0]
            return raw
        except Exception:
            print("Entity search failed")
            return []

    def query_similar_relation(
        self, query_vector: List[float], top_k: int = 10
    ) -> List[Dict[str, Any]]:
        try:
            raw = self.client.search(
                collection_name=self.cols.relation,
                data=[query_vector],
                limit=top_k,
                output_fields=["name"],
                search_params={"metric_type": "COSINE", "params": {}},
            )
            if not raw:
                return []
            if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list):
                return raw[0]
            return raw
        except Exception:
            print("Relation search failed")
            return []

    def query_similar_chunk(
        self, query_vector: list[float], top_k: int = 10
    ) -> list[dict]:
        try:
            raw = self.client.search(
                collection_name=self.cols.chunk,
                data=[query_vector],
                limit=top_k,
                output_fields=["text"],  # ✅ 字段名改为 schema 中一致
                search_params={"metric_type": "COSINE", "params": {}},
            )
            if not raw:
                return []
            # Milvus 返回的是嵌套列表
            if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list):
                # 转为列表 of dict
                result = []
                for item in raw[0]:
                    result.append({
                        "chunk_id": item.entity.get("chunk_id"),
                        "text": item.entity.get("text"),
                        "vector": item.entity.get("vector"),
                        "score": item.distance,  # 可选：相似度分数
                    })
                return result
            return raw
        except Exception as e:
            print("Chunk search failed:", e)
            return []


    def query_chunk_id_batch(self, chunk_ids: list[str]) -> list[dict]:
        try:
            if not chunk_ids:
                return []

            ids_expr = ','.join(f'"{cid}"' for cid in chunk_ids)
            filter = f'chunk_id in [{ids_expr}]'

            raw = self.client.query(
                collection_name=self.cols.chunk,
                filter=filter,
                output_fields=["text","vector"],
            )
            return raw
        except Exception as e:
            print("Chunk ID batch query failed:", e)
            return []



    def query_similar_entity_batch(
        self, query_vectors: List[List[float]], top_k: int = 10
    ) -> List[List[Dict[str, Any]]]:
        """Batch entity similarity search using Milvus."""
        try:
            raw_results = self.client.search(
                collection_name=self.cols.entity,
                data=query_vectors,
                limit=top_k,
                output_fields=["name", "description", "chunks_id"],
                search_params={"metric_type": "COSINE", "params": {}},
            )
            if not raw_results:
                return [[] for _ in query_vectors]

            # normalize nested result format
            if isinstance(raw_results, list) and isinstance(raw_results[0], list):
                return raw_results
            else:
                # Some Milvus versions return flat lists for single query
                return [raw_results]
        except Exception as e:
            print(f"Entity batch search failed: {e}")
            return [[] for _ in query_vectors]


    def query_similar_relation_batch(
        self, query_vectors: List[List[float]], top_k: int = 10
    ) -> List[List[Dict[str, Any]]]:
        """Batch relation similarity search."""
        try:
            raw_results = self.client.search(
                collection_name=self.cols.relation,
                data=query_vectors,
                limit=top_k,
                output_fields=["name"],
                search_params={"metric_type": "COSINE", "params": {}},
            )
            if not raw_results:
                return [[] for _ in query_vectors]
            if isinstance(raw_results, list) and isinstance(raw_results[0], list):
                return raw_results
            else:
                return [raw_results]
        except Exception as e:
            print(f"Relation batch search failed: {e}")
            return [[] for _ in query_vectors]

    def query_similar_batch(
        self, query_vectors: List[List[float]], top_k: int = 20
    ) -> List[List[Dict[str, Any]]]:
        """Unified batch similarity query for entity and relation."""
        results = []

        # 并行 entity / relation 查询
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            ent_future = executor.submit(self.query_similar_entity_batch, query_vectors, top_k)
            rel_future = executor.submit(self.query_similar_relation_batch, query_vectors, top_k)
            ent_hits = ent_future.result()
            rel_hits = rel_future.result()

        for e_hits, r_hits in zip(ent_hits, rel_hits):
            merged = []
            merged.extend(
                {
                    "type": "entity",
                    "name": h.get("name"),
                    "description": h.get("description"),
                    "chunks_id": h.get("chunks_id"),
                    "score": h.get("distance"),
                }
                for h in e_hits
            )
            merged.extend(
                {
                    "type": "relation",
                    "name": h.get("name"),
                    "score": h.get("distance"),
                }
                for h in r_hits
            )

            # 用 heapq 取 top_k，避免全量排序
            top_items = heapq.nlargest(top_k, merged, key=lambda x: x.get("score") or -float("inf"))
            results.append(top_items)

        return results
    
    def _extract_field(self, hit: Dict[str, Any], field: str):
        """Helper to safely extract a field supporting both 'wrapped' and 'flat' hit formats."""
        # Some versions return hit["entity"] = {...}, others return hit["name"] directly
        # Try wrapped 'entity' first (for backward compatibility), then fallback to flat.
        if "entity" in hit and isinstance(hit["entity"], dict):
            return hit["entity"].get(field)
        # also support nested under 'fields' key sometimes
        if "fields" in hit and isinstance(hit["fields"], dict):
            return hit["fields"].get(field)
        return hit.get(field)

    def query_similar(
        self, query_vector: List[float], top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """Unified similarity query across entities and relations, robust to pymilvus formats."""
        results: List[Dict[str, Any]] = []

        # entities
        for hit in self.query_similar_entity(query_vector, top_k):
            results.append(
                {
                    "type": "entity",
                    "name": hit.get("name"),
                    "description": hit.get("description"),
                    "chunks_id": hit.get("chunks_id"),
                    "score": hit.get("distance"),
                }
            )

        # relations
        for hit in self.query_similar_relation(query_vector, top_k):
            results.append(
                {
                    "type": "relation",
                    "name": hit.get("name"),
                    "score": hit.get("distance"),
                }
            )
        # filter out hits with no score (or treat None as very low) and sort desc
        sorted_results = sorted(
            results,
            key=lambda x: (x.get("score") is not None, x.get("score")),
            reverse=True,
        )
        # finally slice top_k
        return sorted_results[:top_k]


    @staticmethod
    def _chunks(lst: List[Any], n: int) -> Generator[List[Any], None, None]:
        """Split list into chunks of size n."""
        for i in range(0, len(lst), n):
            yield lst[i : i + n]

    def batch_query_vectors(
        self, names: List[str], collection_name: str, batch_size: int = 100
    ) -> Dict[str, List[float]]:
        """Batch query vectors from Milvus collection.

        Args:
            names: List of names to query.
            collection_name: Name of the collection to query.
            batch_size: Size of each batch.

        Returns:
            Dictionary mapping name to vector.
        """
        result = {}
        if not names:
            return result

        # Remove duplicates and filter valid names
        unique_names = list({n for n in names if isinstance(n, str) and n})

        for chunk in self._chunks(unique_names, batch_size):
            # Build safe IN expression using json.dumps
            safe_vals = ", ".join([json.dumps(v) for v in chunk])
            expr = f"name in [{safe_vals}]"

            try:
                rows = self.client.query(
                    collection_name=collection_name,
                    filter=expr,
                    output_fields=["name", "vector"],
                )
                for row in rows:
                    name = row.get("name")
                    vec = row.get("vector")
                    if name is not None and vec is not None:
                        result[name] = vec
            except Exception as e:
                self.logger.warning(f"Batch query failed on {collection_name}: {e}")

        return result

    # ---------- Graph APIs ----------
    def get_k_hop_subgraph_multi(
        self, start_points: set[str], k_hops: int = 5, max_workers: int = 8
    ) -> nx.Graph:
        import concurrent.futures

        graph = nx.Graph()
        start_points = list(start_points)

        def fetch_subgraph(sp):
            return self.get_k_hop_subgraph(sp, k_hops)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            subgraphs = list(executor.map(fetch_subgraph, start_points))

        for subgraph in subgraphs:
            graph = nx.compose(graph, subgraph)

        return graph

    def get_k_hop_subgraph(self, start_point: str, k_hops: int = 5) -> nx.Graph:
        print(f"Getting k-hop subgraph for {start_point} with {k_hops} hops")
        
        # 批量查询缓存
        entity_cache = {}
        triple_cache = set()
        
        graph = nx.Graph()
        visited = set()
        queue = deque()
        all_triples = set()

        # ========== 优化的种子发现 ==========
        escaped_start = start_point.replace('"', '\\"')
        
        # 批量查询：同时查询实体和关系
        seed_triples = self._batch_query_triples([
            f'head == "{escaped_start}" or tail == "{escaped_start}"',
            f'relation == "{escaped_start}"'
        ])
        
        if seed_triples:  # 找到相关三元组
            # 处理所有种子三元组
            for triple in seed_triples:
                h, r, t = triple["head"], triple["relation"], triple["tail"]
                all_triples.add((h, r, t))
                
                # 如果是关系查询，添加关系节点
                if r == start_point:
                    graph.add_node(start_point, node_type="relation", 
                                original_relation=start_point)
                
                # 添加相关实体到BFS队列
                for entity in (h, t):
                    if entity not in visited:
                        visited.add(entity)
                        queue.append((entity, 0))
        
        # 如果没有找到三元组，直接处理起点
        if not visited:
            visited.add(start_point)
            queue.append((start_point, 0))

        # ========== 优化的BFS扩展 ==========
        current_level = 0
        level_nodes = []
        
        while queue:
            current_node, hops = queue.popleft()
            
            if hops > current_level:
                # 批量处理上一层的所有节点
                if level_nodes:
                    self._process_level_nodes(level_nodes, visited, queue, 
                                            all_triples, triple_cache, hops)
                level_nodes = []
                current_level = hops
            
            if hops < k_hops:
                level_nodes.append(current_node)
        
        # 处理最后一层
        if level_nodes and current_level < k_hops:
            self._process_level_nodes(level_nodes, visited, queue, 
                                    all_triples, triple_cache, current_level + 1)

        # ========== 批量构建图 ==========
        self._build_graph_batch(graph, visited, all_triples, entity_cache)
        
        return graph

    def _batch_query_triples(self, filter_exprs: list[str], limit: int = 1000) -> list[dict]:
        """批量查询三元组"""
        all_results = []
        for expr in filter_exprs:
            try:
                results = self.client.query(
                    collection_name=self.cols.triple,
                    filter=expr,
                    output_fields=["head", "relation", "tail"],
                    limit=limit,
                ) or []
                all_results.extend(results)
            except Exception as e:
                print(f"Triple query failed: {e} | filter={expr}")
        return all_results

    def _process_level_nodes(self, nodes: list[str], visited: set, queue: deque, 
                            all_triples: set, triple_cache: set, next_hop: int):
        """批量处理同一层的节点"""
        if not nodes:
            return
        
        # 构建批量查询条件
        filters = []
        for node in nodes:
            escaped_node = node.replace('"', '\\"')
            filters.append(f'head == "{escaped_node}"')
            filters.append(f'tail == "{escaped_node}"')
        
        # 执行批量查询
        batch_results = self._batch_query_triples(filters)
        
        # 处理结果
        for res in batch_results:
            try:
                h, r, t = res["head"], res["relation"], res["tail"]
                triple_key = (h, r, t)
                
                if triple_key in triple_cache:
                    continue
                triple_cache.add(triple_key)
                
                all_triples.add(triple_key)
                
                # 添加新发现的节点到队列
                for neighbor in (h, t):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, next_hop))
                        
            except Exception:
                self.logger.warning("Malformed triple entry: %s", res)

    def _build_graph_batch(self, graph: nx.Graph, visited: set, 
                        all_triples: set, entity_cache: dict):
        """批量构建图结构"""
        # 批量获取实体元数据
        entities_to_fetch = [node for node in visited if node not in entity_cache]
        
        if entities_to_fetch:
            batch_metadata = self._get_entities_metadata_batch(entities_to_fetch)
            entity_cache.update(batch_metadata)
        
        # 批量添加节点
        for node in visited:
            meta = entity_cache.get(node)
            if meta:
                graph.add_node(
                    node,
                    node_type="entity",
                    chunks_id=meta.chunks_id,
                    description=meta.description,
                )
            else:
                graph.add_node(node, node_type="entity", chunks_id=[], description="")
        
        # 添加边
        for h, r, t in all_triples:
            if h in visited and t in visited:
                graph.add_node(r, node_type="relation", original_relation=r)
                graph.add_edge(h, r)
                graph.add_edge(r, t)

    def _get_entities_metadata_batch(self, entity_names: list[str]) -> dict:
        """批量获取实体元数据"""
        if not entity_names:
            return {}
        
        batch_metadata = {}
        
        # 如果Milvus支持IN查询
        try:
            names_escaped = [name.replace('"', '\\"') for name in entity_names]
            filter_expr = f'name in {names_escaped}'
            
            results = self.client.query(
                collection_name=self.cols.entity,
                filter=filter_expr,
                output_fields=["name", "description", "chunks_id"],
                limit=len(entity_names),
            ) or []
            
            for res in results:
                entity = Entity(
                    name=res["name"],
                    description=res.get("description", ""),
                    chunks_id=res.get("chunks_id", []),
                    vector=res.get("vector"),
                )
                batch_metadata[res["name"]] = entity
                
        except Exception:
            # 如果不支持IN查询，回退到单个查询
            self.logger.warning("Batch entity query not supported, falling back to individual queries")
            for name in entity_names:
                metadata = self._get_entity_metadata(name)
                if metadata:
                    batch_metadata[name] = metadata
        
        return batch_metadata
    def query_chunk_id(self, chunk_id: str) -> str:
        import ijson

        with open(self.chunk_path, "r", encoding="utf-8") as f:
            for key, value in ijson.kvitems(f, ""):
                if key == chunk_id:
                    return value
        return None

    def get_all_chunks(self) -> Dict[str, str]:
        """Load all chunk_id->chunk_text mappings from JSON file."""
        if not os.path.exists(self.chunk_path):
            return {}
        with open(self.chunk_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_all_entities(self) -> List[Entity]:
        """Fetch all entities stored in Milvus."""
        try:
            results = self.client.query(
                collection_name=self.cols.entity,
                filter="",
                output_fields=["name", "description", "chunks_id", "vector"],
                limit=16384,
            )
            entities = []
            for r in results:
                entities.append(
                    Entity(
                        name=r.get("name"),
                        description=r.get("description", ""),
                        chunks_id=r.get("chunks_id", []),
                        vector=r.get("vector"),
                    )
                )
            return entities
        except Exception:
            self.logger.exception("Failed to fetch all entities")
            return []

    def get_all_relations(self) -> List[Relation]:
        """Fetch all relations stored in Milvus."""
        try:
            results = self.client.query(
                collection_name=self.cols.relation,
                filter="",
                output_fields=["name", "vector"],
                limit=16384,
            )
            relations = []
            for r in results:
                relations.append(
                    Relation(
                        name=r.get("name"),
                        vector=r.get("vector"),
                    )
                )
            return relations
        except Exception:
            self.logger.exception("Failed to fetch all relations")
            return []

    def get_all_triples(self) -> List[Triple]:
        """Fetch all triples stored in Milvus."""
        try:
            results = self.client.query(
                collection_name=self.cols.triple,
                filter="",
                output_fields=["head", "relation", "tail"],
                limit=16384,
            )
            triples = []
            for r in results:
                triples.append(
                    Triple(
                        head=r.get("head"),
                        relation=r.get("relation"),
                        tail=r.get("tail"),
                    )
                )
            return triples
        except Exception:
            self.logger.exception("Failed to fetch all triples")
            return []

    def query_chunks():
        pass