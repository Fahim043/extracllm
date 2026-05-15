import os
import uuid
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from app.config import QDRANT_COLLECTION, QDRANT_URL
from .schemas import EvidenceChunk
from .embeddings import embed_passages, embed_query


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def get_collection_name() -> str:
    return os.getenv("QDRANT_COLLECTION", QDRANT_COLLECTION)


def point_id_for_chunk(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def ensure_collection(vector_size: int = 768):
    client = get_qdrant_client()
    collection_name = get_collection_name()

    collections = client.get_collections().collections
    existing = [c.name for c in collections]

    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        return

    try:
        collection = client.get_collection(collection_name)
        vectors_config = collection.config.params.vectors
        current_size = getattr(vectors_config, "size", None)
        if current_size and current_size != vector_size:
            client.delete_collection(collection_name)
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
    except Exception:
        return


def index_chunks(chunks: List[EvidenceChunk]) -> Dict[str, Any]:
    if not chunks:
        return {
            "indexed_chunks": 0,
            "message": "No chunks to index",
        }

    vectors = embed_passages([chunk.text for chunk in chunks])
    vector_size = len(vectors[0])

    ensure_collection(vector_size=vector_size)

    points = []

    for idx, chunk in enumerate(chunks):
        payload = {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "filename": chunk.filename,
            "page_number": chunk.page_number,
            "text": chunk.text,
            "extraction_method": chunk.extraction_method,
            "page_confidence": chunk.page_confidence,
            "quality_flags": chunk.quality_flags,
            "language_hint": chunk.language_hint,
        }

        points.append(
            PointStruct(
                id=point_id_for_chunk(chunk.chunk_id),
                vector=vectors[idx],
                payload=payload,
            )
        )

    client = get_qdrant_client()
    result = client.upsert(
        collection_name=get_collection_name(),
        points=points,
    )

    return {
        "indexed_chunks": len(points),
        "collection": get_collection_name(),
        "status": str(getattr(result, "status", "ok")),
    }


def search_chunks(
    query: str,
    document_id: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    client = get_qdrant_client()
    collection_name = get_collection_name()

    query_vector = embed_query(query)

    qdrant_filter = None
    if document_id:
        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )

    try:
        if hasattr(client, "search"):
            results = client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                query_filter=qdrant_filter,
                limit=top_k,
                with_payload=True,
            )
        else:
            results = client.query_points(
                collection_name=collection_name,
                query=query_vector,
                query_filter=qdrant_filter,
                limit=top_k,
                with_payload=True,
            ).points
    except UnexpectedResponse as exc:
        if exc.status_code == 404:
            return []
        raise

    output = []
    for hit in results:
        payload = hit.payload or {}
        payload["score"] = float(hit.score)
        output.append(payload)

    return output
