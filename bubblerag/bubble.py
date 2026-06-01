from bubblerag.llm import OpenAILLM
from bubblerag.embedding import OpenAIEmbedding
from bubblerag.storage.milvus import MilvusVectorStorage
import networkx as nx
import heapq
from typing import Optional, Dict, Any, List, Set, Tuple, Generator
import json
from bubblerag.utils import parse_code, cosine_similarity
from prompt.steiner import (
    EXTRACT_KEYWORD_PROMPT,
    MARKING_NODES_PROMPT,
    BFS_PROMPT,
    ANSWER_USER_PROMPT,
    WIKIQA_PROMPT,
    FIX_PARSE_PROMPT,
    TEST_KEYWORD_EXTRACTION_PROMPT,
    EARLY_QUERY_PROMPT,
    ABLATION_KEYWORD_EXTRACTION_PROMPT,
)
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import time


ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_CYAN = "\033[36m"
ANSI_MAGENTA = "\033[35m"
ANSI_YELLOW = "\033[33m"
ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"


@dataclass
class BubbleRAGConfig:
    """Configuration for BubbleRAG retrieval and query expansion."""

    # Search and graph parameters
    top_k_kycandidate: int = 5
    subgraph_hop_count: int = 2
    dijkstra_max_steps: int = 10
    node_min_weight: float = 0.01
    node_default_weight: float = 1.0
    completeness_penalty_factor: float = 1
    top_k_trees: int = 5
    wheather_use_llm_bfs: bool = False
    bfs_step: int = 4
    bfs_min_k: int = 2
    use_anchor_specialization: bool = True
    use_schema_relaxation: bool = True
    use_ceg_ranking: bool = True



class Tree:
    def __init__(self, nodes_info: dict):
        self.nodes = nodes_info or {}

    def nodes_set(self):
        """Return the set of node names in this tree."""
        return set(self.nodes.keys())

    def to_text(self, graph: nx.Graph) -> str:
        """Convert current tree to readable text including node info and internal edges.
        - Show edges if nodes are connected in the graph.
        - Show isolated nodes explicitly if they have no internal edges.
        """
        lines = []

        node_keys = set(self.nodes.keys())
        edges_added = set()
        connected_nodes = set()

        # === 1️⃣ 输出边信息（优先显示有连接的节点） ===
        lines.append("Connections:")
        for u in node_keys:
            if u not in graph:
                continue
            for v in graph.neighbors(u):
                if v in node_keys and (v, u) not in edges_added:
                    lines.append(f"[{u}] - [{v}]")
                    edges_added.add((u, v))
                    connected_nodes.update([u, v])

        # 输出节点详细信息
        lines.append("\nNodes:")
        for n in node_keys:
            lines.append(f"{n}")

        return "\n".join(lines)

    def get_chunks(self) -> set:
        chunks = set()
        for info in self.nodes.values():
            for cid in info.get("chunks_id", []):
                chunks.add(str(cid))
        return chunks
    
    def neighbors_with_sources(self, graph: nx.Graph):
        """Return neighbors not in the tree, with info on which current nodes connect to them."""
        node_keys = set(self.nodes.keys())
        neighbor_map = {}

        for node in node_keys:
            if node not in graph:
                continue
            for nbr in graph.neighbors(node):
                if nbr not in node_keys:
                    neighbor_map.setdefault(nbr, set()).add(node)

        # 格式化输出
        return [
            {"neighbor": n, "connected_to": sorted(list(srcs))}
            for n, srcs in neighbor_map.items()
        ]
    
    def expand_with_nodes(self, new_nodes, graph: nx.Graph, default_weight: float = 1.0):
        """Return a new Tree expanded with additional nodes (copied from graph)."""
        new_nodes_info = dict(self.nodes)  # 拷贝当前节点信息
        print(f"Expanding tree with nodes: {new_nodes}")
        
        for node in new_nodes:
            if node in new_nodes_info:  # 已存在则跳过
                continue
            if node not in graph.nodes:
                continue

            node_attr = graph.nodes[node]
            new_nodes_info[node] = {
                "weight": node_attr.get("weight", default_weight),
                "description": node_attr.get("description", ""),
                "chunks_id": node_attr.get("chunks_id", []),
                "node_type": node_attr.get("node_type", "unknown")
            }
        return Tree(new_nodes_info)

    def merge_with_tree(self, other_tree, graph: nx.Graph, default_weight: float = 1.0):
        """Merge current tree with another tree, returning a new Tree."""
        combined_nodes = set(self.nodes.keys()).union(set(other_tree.nodes.keys()))
        return self.expand_with_nodes(combined_nodes, graph, default_weight)


class BubbleRAGEngine:
    def __init__(
        self,
        vector_storage: MilvusVectorStorage,
        llm: OpenAILLM,
        embedding: OpenAIEmbedding,
        config: BubbleRAGConfig = BubbleRAGConfig(),
    ):
        self.vector_storage = vector_storage
        self.llm = llm
        self.embedding = embedding
        self.config = config

    def get_keyword_candidates(self, keyword_emb, top_k: int):
        return self.vector_storage.query_similar(keyword_emb, top_k)

    def mark_nodes(self, candidates, keywords, query):
        try:
            nodes_raw = self.llm.predict(
                MARKING_NODES_PROMPT.format(
                    user_query=query, keywords=keywords, candidate_nodes=candidates
                )
            )
            print(nodes_raw)
            nodes_json = parse_code(nodes_raw, "json")
            parsed_data = json.loads(nodes_json)
            nodes = parsed_data["nodes"]
            group_weights = parsed_data["group_weights"]
            return nodes, group_weights
        except Exception as e:
            print("Node marking failed, retry")
            nodes_raw = self.llm.predict(FIX_PARSE_PROMPT.format(code_snippet=nodes_raw, error_reason=str(e)))
            print(nodes_raw)
            nodes_json = parse_code(nodes_raw, "json")
            parsed_data = json.loads(nodes_json)
            nodes = parsed_data["nodes"]
            group_weights = parsed_data["group_weights"]
            return nodes, group_weights

    def dijkstra_step(
        self, graph: nx.Graph, source_node: str, history: Dict[str, Any]
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """Perform one Dijkstra step: expand exactly one node from the PQ.

        Args:
            graph: NetworkX graph.
            source_node: Source node for Dijkstra.
            history: History dictionary containing algorithm state.

        Returns:
            Tuple of (the node expanded in this step, updated history).
            Returns (None, history) if no progress was made.
        """
        pq = history[source_node]["pq"]
        visited = history[source_node]["visited"]
        distances = history[source_node]["distances"]
        predecessors = history[source_node]["predecessors"]

        while pq:
            curdist, curnode = heapq.heappop(pq)
            if curnode in visited:
                continue

            # Mark as visited
            visited.append(curnode)

            # Relax neighbors
            for neighbor in graph.neighbors(curnode):
                if neighbor in visited:
                    continue
                neighbor_weight = graph.nodes[neighbor].get(
                    "weight", self.config.node_default_weight
                )
                newdist = curdist + neighbor_weight

                if newdist < distances[neighbor]:
                    distances[neighbor] = newdist
                    predecessors[neighbor] = curnode
                    heapq.heappush(pq, (newdist, neighbor))

            return curnode, history

        return None, history  # nothing left

    def multi_source_dijkstra_intersection_generator(
        self,
        graph: nx.Graph,
        candidate_keys: List[str],
    ) -> Generator[List[Tuple[Tuple, Dict[str, Any]]], None, None]:
        """Multi-source Dijkstra algorithm generator for finding Steiner trees.

        Args:
            graph: NetworkX Graph instance.
            candidate_keys: List of terminal nodes.
            max_steps: Maximum exploration steps.

        Yields:
            List of (canonical_edges, tree_info) tuples for each step.
        """
        max_steps = self.config.dijkstra_max_steps

        if len(candidate_keys) < 2:
            return

        # Initialize exploration state for each terminal
        history = {}
        for source in candidate_keys:
            distances = {node: float("inf") for node in graph.nodes}
            distances[source] = graph.nodes[source].get(
                "weight", self.config.node_default_weight
            )
            predecessors = {}
            visited = []
            pq = [(distances[source], source)]
            history[source] = {
                "distances": distances,
                "predecessors": predecessors,
                "visited": visited,
                "pq": pq,
            }

        yielded_tree_signatures = set()
        processed_intersections = set()

        def path_to_undirected_edges(path: List[str]) -> Set[frozenset]:
            """Convert path to undirected edge set."""
            edges = set()
            for i in range(len(path) - 1):
                a, b = path[i], path[i + 1]
                edges.add(frozenset((a, b)))
            return edges

        def calculate_tree_cost(
            canonical_edges: Tuple,
        ) -> Tuple[Dict[str, Any], Set[str]]:
            nodes_in_tree = set()
            chunks_in_tree = set()  # 用 set 存去重

            for u, v in canonical_edges:
                nodes_in_tree.add(u)
                nodes_in_tree.add(v)

            total_weight = 0.0
            for n in nodes_in_tree:
                node_attr = graph.nodes[n]
                w = node_attr.get("weight", self.config.node_default_weight)
                total_weight += w if w is not None else self.config.node_default_weight

                # 如果是实体节点，合并 chunks
                if node_attr.get("node_type") == "entity":
                    chunks_in_tree.update(node_attr.get("chunks_id", []))

            normalized_cost = total_weight / max(1, len(nodes_in_tree))
            return {
                "total_weight": total_weight,
                "node_count": len(nodes_in_tree),
                "normalized_cost": normalized_cost,
                "nodes": nodes_in_tree,
            }, chunks_in_tree

        step_count = 0
        while step_count < max_steps:
            step_count += 1

            # Perform one Dijkstra step for each terminal
            active_sources = []
            for source_node in candidate_keys:
                if history[source_node]["pq"]:
                    node, history = self.dijkstra_step(graph, source_node, history)
                    if node:
                        active_sources.append(source_node)

            if not active_sources:
                break

            current_step_trees = []

            # Build visited node mapping
            visited_by_terminal = {}
            for terminal in candidate_keys:
                for visited_node in history[terminal]["visited"]:
                    if visited_node not in visited_by_terminal:
                        visited_by_terminal[visited_node] = []
                    visited_by_terminal[visited_node].append(terminal)

            # Check for new intersection points (only entity nodes)
            for node, terminals in visited_by_terminal.items():
                if len(terminals) > 1:
                    node_type = graph.nodes.get(node, {}).get("node_type")
                    if node_type != "entity":
                        continue

                    terminals_sorted = tuple(sorted(terminals))
                    combination_key = (node, terminals_sorted)

                    if combination_key in processed_intersections:
                        continue

                    processed_intersections.add(combination_key)

                    # Build paths
                    paths = {}
                    valid_intersection = True

                    for terminal in terminals:
                        path = []
                        current = node

                        while current in history[terminal]["predecessors"]:
                            path.append(current)
                            current = history[terminal]["predecessors"][current]

                        if current == terminal:
                            path.append(terminal)
                            path.reverse()
                            paths[terminal] = path
                        else:
                            valid_intersection = False
                            break

                    if not valid_intersection:
                        continue

                    # Merge paths into undirected edge set
                    merged_edges = set()
                    for terminal in terminals_sorted:
                        if terminal in paths:
                            merged_edges |= path_to_undirected_edges(paths[terminal])

                    # Generate canonical signature
                    canonical_edges = tuple(
                        sorted([tuple(sorted(list(edge))) for edge in merged_edges])
                    )

                    if canonical_edges not in yielded_tree_signatures:
                        yielded_tree_signatures.add(canonical_edges)

                        tree_cost, all_chunks = calculate_tree_cost(canonical_edges)
                        tree_info = {
                            "intersection_node": node,
                            "terminals": list(terminals_sorted),
                            "step": step_count,
                            "paths": paths,
                            "cost_info": tree_cost,
                            "all_chunks": all_chunks,
                        }
                        current_step_trees.append((canonical_edges, tree_info))

            if current_step_trees:
                yield current_step_trees

    def compute_tree_completeness(
        self,
        canonical_nodes: Tuple,
        group_terminals: List[List[str]],
        group_weights: List[float],
        penalty_factor: float = 1,
    ) -> Dict[str, Any]:
        """Compute completeness using exponential function.

        - Most complete → score = 1 (e^0)
        - Missing more → score > 1, grows exponentially
        - penalty_factor controls growth sensitivity
        """

        # 如果没有组，返回 score=1（最完整）
        if not group_terminals:
            return {
                "score": 1.0,
                "penalty_factor": penalty_factor,
                "base_score": 0.0,  # 缺失比例
                "group_presence": [],
                "missing_weight": 0.0,
                "total_weight": 0.0,
            }

        # 提取树中所有节点
        tree_nodes = canonical_nodes

        # 处理权重
        if not isinstance(group_weights, list) or len(group_weights) != len(
            group_terminals
        ):
            raw_weights = [1.0] * len(group_terminals)
        else:
            raw_weights = [
                max(0.0, float(w)) if isinstance(w, (int, float)) else 1.0
                for w in group_weights
            ]

        # 检查每组是否存在
        group_presence = []
        effective_weights = []

        for group, weight in zip(group_terminals, raw_weights):
            if not group:
                continue
            present = any(node in tree_nodes for node in group)
            group_presence.append(present)
            effective_weights.append(weight)

        if not effective_weights:
            return {
                "score": 1.0,
                "penalty_factor": penalty_factor,
                "base_score": 0.0,
                "group_presence": [],
                "missing_weight": 0.0,
                "total_weight": 0.0,
            }

        # 计算总权重和缺失权重
        total_w = sum(effective_weights)

        if total_w <= 0:
            effective_weights = [1.0] * len(effective_weights)
            total_w = len(effective_weights)

        missing_weight = sum(
            weight
            for weight, present in zip(effective_weights, group_presence)
            if not present
        )
        # 缺失比例
        missing_ratio = missing_weight / total_w if total_w > 0 else 1.0

        # 指数放大缺失比例，最完整 score = e^0 = 1
        k = penalty_factor  # 控制缺失放大敏感度
        score = math.exp(k * missing_ratio)

        return {
            "score": score,
            "penalty_factor": penalty_factor,
            "base_score": missing_ratio,  # 原始缺失比例
            "group_presence": group_presence,
            "missing_weight": missing_weight,
            "total_weight": total_w,
        }
    
    def gen_chunk_context(self, query_emb, chunk_set, max_chunks=20):

        chunks = self.vector_storage.query_chunk_id_batch(list(chunk_set)) or []
        sim_chunks = []
        
        valid_chunks = [
            c for c in chunks 
            if c.get("vector") and len(c["vector"]) > 0
        ]

        if len(valid_chunks) > max_chunks:
            valid_chunks.sort(
                key=lambda c: cosine_similarity(
                    query_emb, c["vector"]
                ),
                reverse=True,
            )
            chunks = valid_chunks[:max_chunks] 

        if len(chunks) < max_chunks:
            sim_chunks = self.vector_storage.query_similar_chunk(query_emb, max_chunks - len(chunks)) or []

        contents = []
        for c in chunks:
            contents.append(c.get("text", ""))
        for c in sim_chunks:
            contents.append(c.get("text", ""))

        contents = list(set(contents))  # 去重

        chunk_context = "\n\n".join(contents)
        return chunk_context


    def query(self, query: str, mode: str = "default") -> str:
        """
        Run a BubbleRAG query over the KG.
        """
        # === Step 1: Query Embedding & Keyword Extraction ===
        query_emb = self.embedding.embed(query)

        context = []

        if self.config.use_schema_relaxation:
            community_chunks = self.vector_storage.query_similar_chunk(query_emb, 15)
            for chunk in community_chunks:
                context.append(f" - {chunk.get('text', '')}")
            print("\n".join(context))

            early_res_raw = self.llm.predict(
                EARLY_QUERY_PROMPT.format(context="\n".join(context), user_query=query)
            )
            early_res_json = json.loads(parse_code(early_res_raw))
            thought = early_res_json.get("thought", "")
            answer = early_res_json.get("answer", "")
            if answer:
                print("early stopping with chunk answer:")
                return {"context": context, "thought": thought, "answer": answer}

        keyword_prompt = (
            TEST_KEYWORD_EXTRACTION_PROMPT
            if self.config.use_anchor_specialization
            else ABLATION_KEYWORD_EXTRACTION_PROMPT
        )
        keywords_raw = self.llm.predict(
            keyword_prompt.format(context="\n".join(context), user_query=query)
        )
        print(keywords_raw)
        keywords_json = parse_code(keywords_raw, "json")
        keywords = json.loads(keywords_json).get("keywords", [])
        print(f"{ANSI_BOLD}{ANSI_CYAN}Extracted keywords{ANSI_RESET}: {keywords}")

        # === Step 2: Collect candidates ===
        unclear_candidates = []
        keyword_embs = self.embedding.embed_batch(keywords)
        batch_results = self.vector_storage.query_similar_batch(keyword_embs, self.config.top_k_kycandidate)
        unclear_candidates = [hit for sublist in batch_results for hit in sublist]

        candidates = []
        for c in unclear_candidates:
            candidates.append(c['name'])
            print(c['name'])
        candidates = list(set(candidates))  # 去重
        
        terminal_nodes, group_weights = self.mark_nodes(
            candidates, keywords, query
        )

        terminal_nodes = [list(set(group[:6])) for group in terminal_nodes if group]

        print(
            f"{ANSI_BOLD}{ANSI_MAGENTA}Terminal groups{ANSI_RESET}: {terminal_nodes}"
        )
        print(
            f"{ANSI_BOLD}{ANSI_MAGENTA}Group weights{ANSI_RESET}: {group_weights}"
        )

        # === Step 3: Build graph ===
        candidate_keys = {node for group in terminal_nodes for node in group}
        graph = self._build_candidate_graph(candidate_keys)

        # === Step 4: Assign weights ===
        self._assign_node_weights(graph, query_emb)
        print(
            f"{ANSI_BOLD}{ANSI_CYAN}Final graph{ANSI_RESET}: "
            f"{len(graph.nodes)} nodes, {len(graph.edges)} edges"
        )

        # === Step 5: Steiner trees ===
        all_trees = self._generate_steiner_trees(
            graph, candidate_keys, terminal_nodes, group_weights
        )

        # === Step 6: Wrap Trees & Sort ===
        top_trees = []
        top_trees_info = []

        for tr in sorted(all_trees, key=lambda x: x["refined_score"])[:self.config.top_k_trees]:
            top_trees.append(Tree(tr['nodes_info']))
            top_trees_info.append(tr)

        # === Step 7: Pretty print ===
        self._print_top_trees(top_trees_info)

        # === Step 8: BFS Search on top trees ===
        graph_context = ""
        chunk_set = set()

        start_time = time.time()

        def process_tree(t):
            new_tree = self._bfs_search(
                t,
                graph,
                query,
                max_depth=self.config.bfs_step,
                k=self.config.bfs_min_k,
                use_llm=self.config.wheather_use_llm_bfs,
            )
            return new_tree

        final_tree = Tree({})

        if len(top_trees) <= 1:
            # 单个树，直接处理
            for t in top_trees:
                new_tree = process_tree(t)
                final_tree = final_tree.merge_with_tree(new_tree, graph)
        else:
            # 多个树，并行处理
            print(
                f"{ANSI_BOLD}{ANSI_CYAN}Processing {len(top_trees)} trees in parallel...{ANSI_RESET}"
            )

            with ThreadPoolExecutor(
                max_workers=min(4, len(top_trees))
            ) as executor:

                future_to_tree = {
                    executor.submit(process_tree, t): t for t in top_trees
                }

                for future in as_completed(future_to_tree):
                    try:
                        new_tree = future.result(timeout=3000)
                        final_tree = final_tree.merge_with_tree(new_tree, graph)
                    except Exception as e:
                        print(f"Tree processing failed: {e}")

        graph_context += final_tree.to_text(graph) + "\n\n"

        chunk_set.update(final_tree.get_chunks())

        print("BFS Search time: ", time.time() - start_time)

        chunk_context = self.gen_chunk_context(query_emb,chunk_set)

        print("=== Graph Context ===")
        print(graph_context)
        print("=" * 50)
        print("=== Chunk Context ===")
        print(chunk_context)
        print("=" * 50)

        if mode == "default":
            prompt_template = ANSWER_USER_PROMPT
        elif mode == "2wiki":
            prompt_template = WIKIQA_PROMPT
        else:
            prompt_template = ANSWER_USER_PROMPT
            
        res = self.llm.predict(
            prompt_template.format(
                user_query=query,
                graph_context=graph_context,
                chunk_context=chunk_context,
            )
        )
        res_json = json.loads(parse_code(res, "json"))
        thought = res_json.get("thought", "")
        answer = res_json.get("answer", "")
        return {"context": graph_context + "\n\n" + chunk_context, "thought": thought, "answer": answer}
        
    # ----------------- Helpers -----------------
    def _build_candidate_graph(self, candidate_keys: set) -> nx.Graph:
        return self.vector_storage.get_k_hop_subgraph_multi(
            candidate_keys, k_hops=self.config.subgraph_hop_count
        )

    def _assign_node_weights(self, graph: nx.Graph, query_emb):
        """Assign similarity-based weights to graph nodes."""
        entity_nodes = [
            n for n, d in graph.nodes(data=True) if d.get("node_type") == "entity"
        ]
        relation_nodes = [
            n for n, d in graph.nodes(data=True) if d.get("node_type") == "relation"
        ]

        entity_embs = self.vector_storage.batch_query_vectors(
            entity_nodes, "kg_entities", batch_size=500
        )
        relation_embs = self.vector_storage.batch_query_vectors(
            relation_nodes, "kg_relations", batch_size=500
        )

        for node, data in graph.nodes(data=True):
            vec = (
                entity_embs.get(node)
                if data.get("node_type") == "entity"
                else relation_embs.get(node)
            )
            if vec is not None:
                try:
                    sim = cosine_similarity(query_emb, vec)
                    data["weight"] = max(self.config.node_min_weight, 1.0 - sim)
                except Exception as e:
                    self._log(f"Similarity failed for {node}: {e}")
                    data["weight"] = self.config.node_default_weight
            else:
                data["weight"] = self.config.node_default_weight

    def _generate_steiner_trees(
            self, graph, candidate_keys, terminal_nodes, group_weights
        ):
        """Generate Steiner trees including baseline tree (all terminal groups together) and individual terminal node baselines."""
        all_trees, tree_counter = [], 0

        def get_node_key(node):
            return node["name"] if isinstance(node, dict) else node

        # ======================================
        # === 1. Baseline tree (all groups) ===
        # ======================================
        baseline_nodes = [
            get_node_key(node)
            for group in terminal_nodes
            for node in group
            if get_node_key(node) in graph.nodes
        ]

        baseline_nodes_info = {
            n: {
                "description": graph.nodes[n].get("description", ""),
                "weight": graph.nodes[n].get("weight", self.config.node_default_weight),
                "chunks_id": graph.nodes[n].get("chunks_id", []),
                **graph.nodes[n],
            }
            for n in baseline_nodes
        }

        baseline_edges = [
            (u, v)
            for u in baseline_nodes
            for v in baseline_nodes
            if u != v and graph.has_edge(u, v)
        ]

        total_weight = sum(info["weight"] for info in baseline_nodes_info.values())
        normalized_cost = total_weight / max(1, len(baseline_nodes))
        cost_info = {
            "total_weight": total_weight,
            "node_count": len(baseline_nodes),
            "normalized_cost": normalized_cost,
            "nodes": baseline_nodes,
        }

        comp = self.compute_tree_completeness(
            set(baseline_nodes),
            [[get_node_key(n) for n in group] for group in terminal_nodes],
            group_weights,
            penalty_factor=self.config.completeness_penalty_factor,
        )
        refined_score = comp.get("score", 0.0) * normalized_cost
        node_chunks = set().union(*(info.get("chunks_id", []) for info in baseline_nodes_info.values()))
        tree_counter += 1

        all_trees.append({
            "nodes_info": baseline_nodes_info,
            "tree_number": tree_counter,
            "canonical_edges": tuple(sorted(baseline_edges)),
            "tree_info": {
                "intersection_node": None,
                "terminals": list(baseline_nodes),
                "step": 0,
                "paths": {},
                "cost_info": cost_info,
                "type": "baseline_all_groups", # Added type for clarity
            },
            "cost_info": cost_info,
            "completeness": comp,
            "refined_score": refined_score,
            "all_chunks": node_chunks,
        })

        # ----------------------------------------------------------------------
        # ----------------------------------------------------------------------

        # ==================================================
        # === 2. Baseline trees (each terminal node group) ===
        # ==================================================
        for group_index, group in enumerate(terminal_nodes):
            # Filter nodes to include only those in the current group and the graph
            group_nodes = [
                get_node_key(node)
                for node in group
                if get_node_key(node) in graph.nodes
            ]

            # Skip if the group is empty after filtering
            if not group_nodes:
                continue
                
            # Get info for nodes in the current group
            group_nodes_info = {
                n: {
                    "description": graph.nodes[n].get("description", ""),
                    "weight": graph.nodes[n].get("weight", self.config.node_default_weight),
                    "chunks_id": graph.nodes[n].get("chunks_id", []),
                    **graph.nodes[n],
                }
                for n in group_nodes
            }

            # Edges among nodes in the current group
            group_edges = [
                (u, v)
                for u in group_nodes
                for v in group_nodes
                if u != v and graph.has_edge(u, v)
            ]

            # Cost calculation
            total_weight = sum(info["weight"] for info in group_nodes_info.values())
            normalized_cost = total_weight / max(1, len(group_nodes))
            cost_info = {
                "total_weight": total_weight,
                "node_count": len(group_nodes),
                "normalized_cost": normalized_cost,
                "nodes": group_nodes,
            }

            # Completeness calculation
            # The completeness is calculated against ALL terminal groups, 
            # but only the current group's nodes are present.
            comp = self.compute_tree_completeness(
                set(group_nodes), # Nodes in this tree
                [[get_node_key(n) for n in g] for g in terminal_nodes], # All required terminals
                group_weights,
                penalty_factor=self.config.completeness_penalty_factor,
            )
            
            refined_score = comp.get("score", 0.0) * normalized_cost
            node_chunks = set().union(*(info.get("chunks_id", []) for info in group_nodes_info.values()))
            tree_counter += 1

            all_trees.append({
                "nodes_info": group_nodes_info,
                "tree_number": tree_counter,
                "canonical_edges": tuple(sorted(group_edges)),
                "tree_info": {
                    "intersection_node": None,
                    "terminals": list(group_nodes),
                    "step": 0,
                    "paths": {},
                    "cost_info": cost_info,
                    "type": f"baseline_group_{group_index}", # Added type for clarity
                },
                "cost_info": cost_info,
                "completeness": comp,
                "refined_score": refined_score,
                "all_chunks": node_chunks,
            })
        
        # ----------------------------------------------------------------------
        # ----------------------------------------------------------------------

        # ==========================================
        # === 3. Multi-source Steiner trees ===
        # ==========================================
        for step_trees in self.multi_source_dijkstra_intersection_generator(graph, list(candidate_keys)):
            for canonical_edges, tree_info in step_trees:
                tree_counter += 1
                canonical_nodes = {n for edge in canonical_edges for n in edge}

                nodes_info = {
                    n: {
                        "description": graph.nodes[n].get("description", ""),
                        "weight": graph.nodes[n].get("weight", self.config.node_default_weight),
                        "chunks_id": graph.nodes[n].get("chunks_id", []),
                        **graph.nodes[n],
                    }
                    for n in canonical_nodes
                }

                comp = self.compute_tree_completeness(
                    canonical_nodes,
                    [[get_node_key(n) for n in group] for group in terminal_nodes],
                    group_weights,
                    penalty_factor=self.config.completeness_penalty_factor,
                )
                cost_info = tree_info["cost_info"]
                refined_score = comp.get("score", 0.0) * cost_info["normalized_cost"]
                node_chunks = set().union(*(info.get("chunks_id", []) for info in nodes_info.values()))

                tree_record = {
                    "nodes_info": nodes_info,
                    "tree_number": tree_counter,
                    "canonical_edges": canonical_edges,
                    "tree_info": {**tree_info, "type": "multi_source_steiner"}, # Added type for clarity
                    "cost_info": cost_info,
                    "completeness": comp,
                    "refined_score": refined_score,
                    "all_chunks": node_chunks,
                }

                if not self.config.use_ceg_ranking:
                    return [tree_record]

                all_trees.append(tree_record)

        return all_trees


    def _print_top_trees(self, tree_objects):
        """Print top-k Steiner trees using nodes_info (no graph lookup needed)."""
        print("\n" + ANSI_DIM + "=" * 90 + ANSI_RESET)
        print(
            f"{ANSI_BOLD}{ANSI_CYAN}FINAL RESULTS{ANSI_RESET}: "
            f"Found {ANSI_BOLD}{len(tree_objects)}{ANSI_RESET} Steiner tree(s)"
        )
        print(ANSI_DIM + "=" * 90 + ANSI_RESET)

        for i, rec in enumerate(tree_objects):
            comp = rec.get("completeness", {})
            cost_info = rec.get("cost_info", {})
            nodes_info = rec.get("nodes_info", {})
            refined_score = rec.get("refined_score", 0.0)

            print(
                f"\n{ANSI_BOLD}{ANSI_GREEN}Ranked #{i}{ANSI_RESET} "
                f"(Tree #{rec.get('tree_number', '?')}):"
            )

            tree_info = rec.get("tree_info", {})
            terminals = tree_info.get("terminals", cost_info.get("nodes", []))
            intersection = tree_info.get("intersection_node", None)
            edges = rec.get("canonical_edges", [])

            # === 基本结构 ===
            print(f"  {ANSI_BOLD}Terminals{ANSI_RESET}: {terminals}")
            print(f"  {ANSI_BOLD}Intersection{ANSI_RESET}: '{intersection}'")

            print(f"  {ANSI_BOLD}Edges{ANSI_RESET}:")
            for u, v in edges:
                print(ANSI_DIM + f"    {u} -- {v}" + ANSI_RESET)

            # === 节点详情 ===
            print(f"  {ANSI_BOLD}Nodes and their info{ANSI_RESET}:")
            for node, info in sorted(nodes_info.items()):
                node_type = info.get("node_type", "unknown")
                weight = info.get("weight", self.config.node_default_weight)
                chunks = info.get("chunks_id", [])
                print(
                    f"    {node} "
                    f"(type: {node_type}, weight: {weight:.4f}, chunks: {chunks})"
                )

            # === 成本信息 ===
            print(
                f"  {ANSI_BOLD}Normalized cost{ANSI_RESET}: "
                f"{cost_info.get('normalized_cost', 0.0):.4f} "
                f"(sum={cost_info.get('total_weight', 0.0):.4f}, "
                f"nodes={cost_info.get('node_count', 0)})"
            )

            # === 完整性信息 ===
            print(
                f"  {ANSI_BOLD}Completeness{ANSI_RESET}: "
                f"{comp.get('score', 0.0):.4f} "
                f"(presence={comp.get('group_presence', [])}, "
                f"missing_weight={comp.get('missing_weight', 0.0):.4f}, "
                f"total_weight={comp.get('total_weight', 0.0):.4f})"
            )

            # === 评分信息 ===
            print(
                f"  {ANSI_BOLD}Refined score{ANSI_RESET}: "
                f"{ANSI_BOLD}{refined_score:.4f}{ANSI_RESET}"
            )

            chunks = rec.get("all_chunks", set())
            print(f"  {ANSI_BOLD}Chunks{ANSI_RESET}: {sorted(chunks)}")

            print(ANSI_DIM + "-" * 72 + ANSI_RESET)



    def _bfs_search(
            self,
            tree: Tree,
            graph: nx.Graph,
            example_query: str,
            max_depth: int = 5,
            k: int = 2,
            use_llm: bool = True,
        ) -> Tree:
        """
        Expand tree step by step using LLM-guided BFS.
        If use_llm is False, directly return k-hop subgraph.
        Stops early if no new nodes are added.
        Uses current_tree.neighbors_with_sources to pass connected_to info to LLM.
        """
        print(f"{ANSI_BOLD}{ANSI_CYAN}\n==== Starting BFS Search ===={ANSI_RESET}")
        current_tree = tree
        depth = 0
        have_picked = []
        while depth < max_depth:
            # 获取邻居及其连接来源节点
            neighbors_struct = current_tree.neighbors_with_sources(graph) # To Check

            neighbors = [c["neighbor"] for c in neighbors_struct]

            neighbors = list(set(neighbors) - set(have_picked))  # 去重并排除已考虑过的节点

            if not neighbors:
                print(
                    f"{ANSI_BOLD}{ANSI_MAGENTA}[Info]{ANSI_RESET} No more neighbors to expand at depth {depth}."
                )
                break

            print(f"{ANSI_DIM}[Depth {depth}] Tree neighbors: {neighbors}{ANSI_RESET}")

            if use_llm:

                candidates_raw = self.llm.predict(
                    BFS_PROMPT.format(
                        user_query=example_query,
                        context=current_tree.to_text(graph),
                        candidates=neighbors,
                        k=k,
                    )
                )
                try:
                    candidates_json = parse_code(candidates_raw, "json")
                    data = json.loads(candidates_json)
                    picked = list(data["candidates"])
                    print(f"picked: {picked}")
                    print(f"reason: {data.get('reason', '')}")
                    if picked not in neighbors:
                        # 抽取错误，添加额外信息重试
                        self.llm
                    have_picked.extend(neighbors) # 记录已考虑过的节点，避免重复，默认贪婪搜索
                    # 检查 picked 是否在邻居内
                except Exception as e:
                    print(
                        f"{ANSI_BOLD}{ANSI_MAGENTA}[Warn]{ANSI_RESET} Failed to parse BFS candidates: {e}"
                    )
                    picked = []
            else:
                # 非 LLM 模式：直接用所有 neighbors
                picked = neighbors

            if picked:
                new_tree = current_tree.expand_with_nodes(
                    picked, graph, self.config.node_default_weight
                )
            else:
                print("Unpicked")
                new_tree = current_tree
            if new_tree.nodes_set() == current_tree.nodes_set():
                print(
                    f"{ANSI_BOLD}{ANSI_GREEN}[Info]{ANSI_RESET} BFS terminated early at depth {depth}: no new nodes added."
                )
                break
            else:
                current_tree = new_tree

            print(f"{ANSI_DIM}{'=' * 30}{ANSI_RESET}")
            print(current_tree.to_text(graph))
            print(f"{ANSI_DIM}{'=' * 30}{ANSI_RESET}")

            depth += 1

        print(f"{ANSI_BOLD}{ANSI_CYAN}==== BFS Search Completed ===={ANSI_RESET}\n")
        return current_tree
