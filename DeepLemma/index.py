"""Index building for vector search and knowledge graph."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import chromadb
from chromadb.errors import InvalidArgumentError
from google.api_core import exceptions as google_exceptions
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.indices.knowledge_graph import KnowledgeGraphIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore.simple_docstore import SimpleDocumentStore
from llama_index.core.storage.index_store.simple_index_store import SimpleIndexStore
from llama_index.vector_stores.chroma import ChromaVectorStore

from DeepLemma.config import Settings
from DeepLemma.models.gemini_client import GeminiEmbedder, GeminiLLM, LocalLLM
from DeepLemma.preprocess import DocumentPreprocessor, PageText
from DeepLemma.storage.metadata_store import DocumentMetadata, MetadataStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DocumentChunk:
    """Represents a chunk of a document for indexing."""

    book_id: str
    book_title: str
    page_number: int
    chunk_id: str
    text: str


def _chunk_pages(
    page_texts: Iterable[PageText],
    book_title: str,
    file_path: Path,
    chunk_size: int = 1024,
    chunk_overlap: int = 150,
) -> Tuple[List[DocumentChunk], List[Document], List]:
    """Chunk pages into overlapping segments and produce nodes."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[DocumentChunk] = []
    nodes: list = []
    kg_documents: list[Document] = []
    for page in page_texts:
        document = Document(
            text=page.text,
            metadata={
                "book_id": page.book_id,
                "book_title": book_title,
                "page_number": page.page_number,
                "file_path": str(file_path),
            },
        )
        page_nodes = splitter.get_nodes_from_documents([document])
        for node in page_nodes:
            chunk = DocumentChunk(
                book_id=page.book_id,
                book_title=book_title,
                page_number=node.metadata.get("page_number", page.page_number),
                chunk_id=getattr(node, "node_id", getattr(node, "id_", "")),
                text=node.text,
            )
            chunks.append(chunk)
            node.metadata.update(document.metadata)
            nodes.append(node)
            kg_documents.append(Document(text=node.text, metadata=node.metadata))
    return chunks, kg_documents, nodes


def _build_models(settings: Settings):
    """Instantiate models: Gemini for vector search, optional local LLM for KG."""
    vector_llm = GeminiLLM(
        model_name=settings.gemini_model_name,
        api_key=settings.google_api_key,
    ).as_llama_index()
    embed_model = GeminiEmbedder(
        embedding_model_name=settings.gemini_embedding_model_name,
        api_key=settings.google_api_key,
    ).as_llama_index()
    kg_llm = (
        LocalLLM(
            endpoint=settings.local_llm_endpoint,
            model=settings.local_llm_model or "local",
            timeout=settings.local_llm_timeout,
        )
        if settings.local_llm_endpoint
        else vector_llm
    )
    return vector_llm, embed_model, kg_llm


def _build_vector_index(nodes: List, settings: Settings, llm, embed_model) -> VectorStoreIndex:
    chroma_client = chromadb.PersistentClient(path=str(settings.persist_dir))
    collection = chroma_client.get_or_create_collection("deeplemma_books")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    persist_dir = settings.persist_dir / "vector_store"
    persist_dir.mkdir(parents=True, exist_ok=True)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        docstore=SimpleDocumentStore(),
        index_store=SimpleIndexStore(),
    )
    try:
        index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            llm=llm,
            embed_model=embed_model,
        )
    except InvalidArgumentError as exc:
        if "dimension" in str(exc).lower():
            logger.warning("Chroma collection dimension mismatch; recreating collection deeplemma_books")
            chroma_client.delete_collection("deeplemma_books")
            collection = chroma_client.get_or_create_collection("deeplemma_books")
            vector_store = ChromaVectorStore(chroma_collection=collection)
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                docstore=SimpleDocumentStore(),
                index_store=SimpleIndexStore(),
            )
            index = VectorStoreIndex(
                nodes=nodes,
                storage_context=storage_context,
                llm=llm,
                embed_model=embed_model,
            )
        else:
            raise
    storage_context.persist(persist_dir=str(persist_dir))
    return index


def _build_knowledge_graph(
    documents: List[Document],
    settings: Settings,
    llm,
    embed_model,
) -> KnowledgeGraphIndex:
    kg_dir = settings.persist_dir / "knowledge_graph"
    kg_dir.mkdir(parents=True, exist_ok=True)
    storage_context = StorageContext.from_defaults(
        docstore=SimpleDocumentStore(),
        index_store=SimpleIndexStore(),
    )
    kg_index = KnowledgeGraphIndex.from_documents(
        documents,
        storage_context=storage_context,
        llm=llm,
        embed_model=embed_model,
        max_triplets_per_chunk=10,
        include_embeddings=True,
    )
    storage_context.persist(persist_dir=str(kg_dir))
    return kg_index


def _derive_title(file_path: Path) -> str:
    cleaned = file_path.stem.replace("_", " ").strip()
    return cleaned or file_path.name


def build_indexes(books_dir: Path, settings: Settings) -> None:
    """Build vector and knowledge-graph indexes from a folder of books."""
    logger.info("Starting ingestion for %s", books_dir)
    preprocessor = DocumentPreprocessor(settings=settings)
    metadata_store = MetadataStore(settings.metadata_path)
    vector_llm, embed_model, kg_llm = _build_models(settings)

    all_nodes: list = []
    kg_documents: list[Document] = []

    for path in books_dir.glob("**/*"):
        if path.suffix.lower() not in {".pdf", ".djvu"} or not path.is_file():
            continue
        logger.info("Processing file %s", path)
        try:
            page_texts = preprocessor.prepare_document(path)
        except Exception as exc:
            logger.exception("Failed to preprocess %s", path)
            raise RuntimeError(f"Preprocessing failed for {path}") from exc

        title = _derive_title(path)
        book_id = (
            page_texts[0].book_id if page_texts else hashlib.sha256(str(path).encode()).hexdigest()[:12]
        )
        metadata_store.upsert_document(
            DocumentMetadata(
                id=book_id,
                title=title,
                file_path=path,
                authors=None,
                language=None,
                extra={},
            )
        )
        _, kg_docs, nodes = _chunk_pages(
            page_texts=page_texts,
            book_title=title,
            file_path=path,
        )
        kg_documents.extend(kg_docs)
        all_nodes.extend(nodes)
        logger.info("Extracted %s chunks from %s", len(nodes), path)

    if not all_nodes:
        logger.warning("No documents found to index in %s", books_dir)
        return

    logger.info("Building vector index (nodes=%s)...", len(all_nodes))
    _build_vector_index(all_nodes, settings, vector_llm, embed_model)
    if settings.disable_kg:
        logger.info("Knowledge graph disabled via flag; skipping KG build")
    else:
        logger.info("Building knowledge graph (chunks=%s)...", len(kg_documents))
        try:
            _build_knowledge_graph(kg_documents, settings, kg_llm, embed_model)
        except google_exceptions.ResourceExhausted as exc:
            logger.warning("Skipping KG build due to model quota exhaustion: %s", exc)
        except Exception:
            logger.exception("Knowledge graph build failed; vector index is still ready")
    logger.info("Index building completed")


__all__ = ["DocumentChunk", "build_indexes"]
