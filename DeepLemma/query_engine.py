"""Query engine for semantic retrieval and prerequisite discovery."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import chromadb
from google.api_core import exceptions as google_exceptions
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core import Settings as LISessionSettings
from llama_index.core.indices.knowledge_graph import KnowledgeGraphIndex
from llama_index.core.storage.docstore.simple_docstore import SimpleDocumentStore
from llama_index.core.storage.index_store.simple_index_store import SimpleIndexStore
from llama_index.vector_stores.chroma import ChromaVectorStore

from DeepLemma.config import Settings
from DeepLemma.models.gemini_client import GeminiEmbedder, GeminiLLM, LocalLLM

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AnswerCitation:
    """Represents a citation for an answer."""

    book_title: str
    page_number: int
    file_path: str
    snippet: str


@dataclass(slots=True)
class ConceptNode:
    """Represents a prerequisite concept node."""

    name: str
    description: str
    sources: List[AnswerCitation] = field(default_factory=list)
    relations: List[str] = field(default_factory=list)


@dataclass(slots=True)
class AnswerResult:
    """Combined answer result with citations and prerequisites."""

    answer_text: str
    citations: List[AnswerCitation]
    prerequisites: List[ConceptNode]


class DeepLemmaQueryEngine:
    """High-level interface for answering questions using RAG and KG."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Always use Gemini for querying/answer synthesis.
        self._llm = GeminiLLM(
            model_name=settings.gemini_model_name, api_key=settings.google_api_key
        ).as_llama_index()
        self._embed_model = GeminiEmbedder(
            embedding_model_name=settings.gemini_embedding_model_name,
            api_key=settings.google_api_key,
        ).as_llama_index()
        LISessionSettings.llm = self._llm
        LISessionSettings.embed_model = self._embed_model
        self.vector_index = self._load_vector_index()
        self.kg_index = None if settings.disable_kg else self._load_kg_index()

    def _load_vector_index(self) -> VectorStoreIndex:
        chroma_client = chromadb.PersistentClient(path=str(self._settings.persist_dir))
        collection = chroma_client.get_or_create_collection("deeplemma_books")
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=str(self._settings.persist_dir / "vector_store"),
        )
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
            llm=self._llm,
            embed_model=self._embed_model,
        )

    def _load_kg_index(self) -> KnowledgeGraphIndex | None:
        kg_dir = self._settings.persist_dir / "knowledge_graph"
        kg_dir.mkdir(parents=True, exist_ok=True)
        storage_context = StorageContext.from_defaults(
            docstore=SimpleDocumentStore(),
            index_store=SimpleIndexStore(),
        )
        try:
            return load_index_from_storage(
                storage_context=storage_context,
                persist_dir=str(kg_dir),
                llm=self._llm,
                embed_model=self._embed_model,
            )
        except FileNotFoundError:
            logger.warning("Knowledge graph storage not found at %s; continuing without KG", kg_dir)
            return None
        except google_exceptions.NotFound:
            logger.warning("Knowledge graph storage missing; continuing without KG")
            return None
        except Exception as exc:
            logger.warning("Failed to load knowledge graph index: %s", exc)
            return None

    def _build_citations(self, source_nodes: List) -> List[AnswerCitation]:
        citations: list[AnswerCitation] = []
        for node in source_nodes:
            meta = getattr(node, "metadata", {}) or {}
            citations.append(
                AnswerCitation(
                    book_title=str(meta.get("book_title", "")),
                    page_number=int(meta.get("page_number", 0)),
                    file_path=str(meta.get("file_path", "")),
                    snippet=node.get_text() if hasattr(node, "get_text") else getattr(node, "text", ""),
                )
            )
        return citations

    def answer_question(self, query: str, top_k: int = 5) -> AnswerResult:
        """Answer a natural-language query with citations and prerequisites."""
        prompt = (
            "You are DeepLemma Library. Use only the provided context to answer. "
            "For each key statement include (book title, page). "
            "Format the response with sections: Answer, Cited pages, Prerequisite concepts.\n\n"
            f"Question: {query}"
        )
        query_engine = self.vector_index.as_query_engine(similarity_top_k=top_k)
        response = query_engine.query(prompt)
        answer_text = str(response)
        citations = self._build_citations(getattr(response, "source_nodes", []))
        prerequisites = self.get_prerequisites(query)
        return AnswerResult(
            answer_text=answer_text,
            citations=citations,
            prerequisites=prerequisites,
        )

    def get_prerequisites(self, query: str, max_depth: int = 2) -> List[ConceptNode]:
        """Return prerequisite concepts leveraging the knowledge graph."""
        concept_nodes: list[ConceptNode] = []
        if self.kg_index is None:
            return concept_nodes
        try:
            graph = self.kg_index.get_networkx_graph()
        except Exception as exc:
            logger.warning("Could not access knowledge graph directly: %s", exc)
            graph = None

        if graph:
            seeds = [node for node in graph.nodes if query.lower() in str(node).lower()]
            visited = set()
            queue = [(seed, 0) for seed in seeds]
            while queue:
                node, depth = queue.pop(0)
                if depth > max_depth or node in visited:
                    continue
                visited.add(node)
                neighbors = list(graph.predecessors(node)) + list(graph.successors(node))
                for neighbor in neighbors:
                    edge_data = (
                        graph.get_edge_data(node, neighbor)
                        or graph.get_edge_data(neighbor, node)
                        or {}
                    )
                    relations = edge_data.get("relation") or edge_data.get("label")
                    relations_list = (
                        relations if isinstance(relations, list) else [relations]
                        if relations
                        else []
                    )
                    concept_nodes.append(
                        ConceptNode(
                            name=str(neighbor),
                            description="",
                            relations=[str(rel) for rel in relations_list],
                            sources=[],
                        )
                    )
                    queue.append((neighbor, depth + 1))

        if not concept_nodes:
            kg_engine = self.kg_index.as_query_engine(response_mode="tree_summarize")
            kg_prompt = (
                "Identify prerequisite concepts (definitions, lemmas, prior theorems) "
                f"needed to understand or prove: {query}. "
                "Return 3-5 bullet points with concept name and short explanation."
            )
            kg_response = kg_engine.query(kg_prompt)
            concept_nodes.append(
                ConceptNode(
                    name="Prerequisites",
                    description=str(kg_response),
                    sources=self._build_citations(getattr(kg_response, "source_nodes", [])),
                    relations=[],
                )
            )

        for node in concept_nodes:
            if node.description:
                continue
            try:
                node.description = self._llm.predict(
                    f"Explain the concept '{node.name}' concisely and list why it is a prerequisite for '{query}'. Limit to 2-3 sentences."
                )
            except Exception:
                node.description = ""
        return concept_nodes


__all__ = [
    "DeepLemmaQueryEngine",
    "AnswerResult",
    "AnswerCitation",
    "ConceptNode",
]
