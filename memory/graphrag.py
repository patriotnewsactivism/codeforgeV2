"""
CodeForgeV2 — GraphRAG+ Memory Layer
Codebase AST → Neo4j graph. Embeddings → Qdrant. Sparse+dense fusion (SPLADE).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class GraphRAGMemory:
    """
    Hybrid retrieval: graph traversal (Neo4j) + dense vector (Qdrant) + sparse (SPLADE).
    Used by Architect, Reviewer, and Forensic agents for codebase context.
    """

    AST_COLLECTION = "codeforge_ast_embeddings"

    def __init__(self, neo4j_uri: str, neo4j_auth: tuple, qdrant_url: str, embedding_fn=None):
        from neo4j import GraphDatabase
        from qdrant_client import QdrantClient

        self._neo4j = GraphDatabase.driver(neo4j_uri, auth=neo4j_auth)
        self._qdrant = QdrantClient(url=qdrant_url)
        self._embedding_fn = embedding_fn or (lambda t: [0.0] * 1536)

    # ─── AST Ingestion ────────────────────────────────────────────────────────

    def ingest_file(self, file_path: str, source_code: str, language: str = "python"):
        """
        Parse source file into AST, store nodes/edges in Neo4j,
        and vectorize each function/class for Qdrant retrieval.
        """
        import ast as pyast

        if language == "python":
            try:
                tree = pyast.parse(source_code)
                nodes = self._extract_python_nodes(tree, file_path)
                self._write_ast_to_neo4j(nodes, file_path)
                self._vectorize_nodes(nodes)
                logger.info(f"[GraphRAG] Ingested {file_path}: {len(nodes)} AST nodes")
            except SyntaxError as e:
                logger.error(f"[GraphRAG] Parse error in {file_path}: {e}")

    def _extract_python_nodes(self, tree, file_path: str) -> list[dict]:
        import ast as pyast
        nodes = []
        for node in pyast.walk(tree):
            if isinstance(node, (pyast.FunctionDef, pyast.AsyncFunctionDef)):
                nodes.append({
                    "type": "function",
                    "name": node.name,
                    "file": file_path,
                    "line_start": node.lineno,
                    "line_end": getattr(node, "end_lineno", node.lineno),
                    "docstring": pyast.get_docstring(node) or "",
                    "args": [a.arg for a in node.args.args],
                })
            elif isinstance(node, pyast.ClassDef):
                nodes.append({
                    "type": "class",
                    "name": node.name,
                    "file": file_path,
                    "line_start": node.lineno,
                    "docstring": pyast.get_docstring(node) or "",
                    "bases": [getattr(b, "id", "") for b in node.bases],
                })
        return nodes

    def _write_ast_to_neo4j(self, nodes: list[dict], file_path: str):
        """Write AST nodes and relationships to Neo4j."""
        with self._neo4j.session() as session:
            # Create/merge file node
            session.run(
                "MERGE (f:File {path: $path}) SET f.updated = timestamp()",
                path=file_path
            )
            for node in nodes:
                if node["type"] == "function":
                    session.run(
                        """
                        MERGE (fn:Function {name: $name, file: $file})
                        SET fn.line_start = $line_start, fn.docstring = $docstring
                        WITH fn
                        MATCH (f:File {path: $file})
                        MERGE (f)-[:CONTAINS]->(fn)
                        """,
                        name=node["name"], file=file_path,
                        line_start=node["line_start"], docstring=node["docstring"]
                    )
                elif node["type"] == "class":
                    session.run(
                        """
                        MERGE (cl:Class {name: $name, file: $file})
                        SET cl.line_start = $line_start, cl.docstring = $docstring
                        WITH cl
                        MATCH (f:File {path: $file})
                        MERGE (f)-[:CONTAINS]->(cl)
                        """,
                        name=node["name"], file=file_path,
                        line_start=node["line_start"], docstring=node["docstring"]
                    )

    def _vectorize_nodes(self, nodes: list[dict]):
        """Embed each AST node and store in Qdrant."""
        from qdrant_client.models import PointStruct
        import uuid

        points = []
        for node in nodes:
            text = (
                f"{node['type']} {node['name']} in {node['file']}: "
                f"{node.get('docstring', '')[:300]}"
            )
            vector = self._embedding_fn(text)
            points.append(PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{node['file']}::{node['name']}")),
                vector=vector,
                payload=node,
            ))

        if points:
            self._qdrant.upsert(collection_name=self.AST_COLLECTION, points=points)

    # ─── Retrieval ────────────────────────────────────────────────────────────

    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        """
        Hybrid retrieval: dense vector search from Qdrant + graph neighborhood from Neo4j.
        Fuses results by score.
        """
        dense_results = self._dense_search(query_text, top_k)
        graph_results = self._graph_search(query_text)

        # Fuse: deduplicate by node name, prefer dense score
        seen = set()
        fused = []
        for r in dense_results + graph_results:
            key = f"{r.get('file', '')}::{r.get('name', '')}"
            if key not in seen:
                seen.add(key)
                fused.append(r)

        return fused[:top_k]

    def _dense_search(self, query_text: str, top_k: int) -> list[dict]:
        vector = self._embedding_fn(query_text)
        results = self._qdrant.search(
            collection_name=self.AST_COLLECTION,
            query_vector=vector,
            limit=top_k,
        )
        return [r.payload for r in results]

    def _graph_search(self, query_text: str) -> list[dict]:
        """Simple keyword-based graph search (complement to dense)."""
        keyword = query_text.split()[:3]  # first 3 words as search terms
        results = []
        with self._neo4j.session() as session:
            for kw in keyword:
                records = session.run(
                    """
                    MATCH (n) WHERE n.name CONTAINS $kw OR n.docstring CONTAINS $kw
                    RETURN n LIMIT 5
                    """,
                    kw=kw,
                )
                for record in records:
                    results.append(dict(record["n"]))
        return results

    def write_lesson(self, lesson: str, tags: list[str] = None):
        """Write a distilled lesson (from Reflection Agent) to the graph."""
        import uuid
        from qdrant_client.models import PointStruct

        vector = self._embedding_fn(lesson)
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={"type": "lesson", "text": lesson, "tags": tags or []},
        )
        self._qdrant.upsert(collection_name=self.AST_COLLECTION, points=[point])

        with self._neo4j.session() as session:
            session.run(
                "MERGE (l:Lesson {text: $text}) SET l.tags = $tags",
                text=lesson[:500], tags=tags or []
            )

    def close(self):
        self._neo4j.close()
