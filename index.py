"""Index building for vector search and knowledge graph."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import chromadb
from llama_index.core import Document, ServiceContext, StorageContext, VectorStoreIndex
from llama_index.core.indices.knowledge_graph import KnowledgeGraphIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from DeepLemma.config import Settings
from DeepLemma.models.gemini_client import GeminiEmbedder, GeminiLLM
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
            kg_documents.append(
                Document(text=node.text, metadata=node.metadata)
            )
    return chunks, kg_documents, nodes


def _build_service_context(settings: Settings) -> ServiceContext:
    llm = GeminiLLM(
        model_name=settings.gemini_model_name,
        api_key=settings.google_api_key,
    ).as_llama_index()
    embed_model = GeminiEmbedder(
        embedding_model_name=settings.gemini_embedding_model_name,
        api_key=settings.google_api_key,
    ).as_llama_index()
    return ServiceContext.from_defaults(llm=llm, embed_model=embed_model)


def _build_vector_index(nodes: List, settings: Settings, service_context: ServiceContext) -> VectorStoreIndex:
    chroma_client = chromadb.PersistentClient(path=str(settings.persist_dir))
    collection = chroma_client.get_or_create_collection("deeplemma_books")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=str(settings.persist_dir / "vector_store"),
    )
    index = VectorStoreIndex.from_nodes(
        nodes,
        storage_context=storage_context,
        service_context=service_context,
    )
    storage_context.persist()
    return index


def _build_knowledge_graph(
    documents: List[Document],
    settings: Settings,
    service_context: ServiceContext,
) -> KnowledgeGraphIndex:
    kg_dir = settings.persist_dir / "knowledge_graph"
    kg_dir.mkdir(parents=True, exist_ok=True)
    storage_context = StorageContext.from_defaults(persist_dir=str(kg_dir))
    kg_index = KnowledgeGraphIndex.from_documents(
        documents,
        storage_context=storage_context,
        service_context=service_context,
        max_triplets_per_chunk=10,
        include_embeddings=True,
    )
    storage_context.persist()
    return kg_index


def _derive_title(file_path: Path) -> str:
    cleaned = file_path.stem.replace("_", " ").strip()
    return cleaned or file_path.name


def build_indexes(books_dir: Path, settings: Settings) -> None:
    """Build vector and knowledge-graph indexes from a folder of books."""
    logger.info("Starting ingestion for %s", books_dir)
    preprocessor = DocumentPreprocessor()
    metadata_store = MetadataStore(settings.metadata_path)
    service_context = _build_service_context(settings)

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

    _build_vector_index(all_nodes, settings, service_context)
    _build_knowledge_graph(kg_documents, settings, service_context)
    logger.info("Index building completed")


__all__ = ["DocumentChunk", "build_indexes"]
