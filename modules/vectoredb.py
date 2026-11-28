import hashlib
import chromadb

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from embedding import (
    embed_documents as qwen_embed_documents,
    embed_question as qwen_embed_question
)


DB_PATH = "./chroma_db"

COLLECTION = "docs"
SUMMARY_COLLECTION = "pdf_summaries"

CANDIDATE_MULTIPLIER = 10


# ==============================
# Qwen Embeddings Adapter
# ==============================

class QwenEmbeddings(Embeddings):
    """
    Connect our existing Qwen embedding functions
    to LangChain Vector Store.
    """

    def embed_documents(self, texts):
        return qwen_embed_documents(texts)

    def embed_query(self, text):
        return qwen_embed_question(text)


_embeddings = QwenEmbeddings()

_client = None


def _get_client():
    global _client

    if _client is None:
        _client = chromadb.PersistentClient(path=DB_PATH)

    return _client


# ==============================
# Vector Stores
# ==============================

def get_collection(collection_name=COLLECTION, reset=False):

    client = _get_client()

    if reset:
        try:
            client.delete_collection(collection_name)
            print(f"Old collection '{collection_name}' deleted.")
        except Exception:
            pass

    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=_embeddings,
        collection_metadata={"hnsw:space": "cosine"}
    )


def get_summary_collection():

    return Chroma(
        client=_get_client(),
        collection_name=SUMMARY_COLLECTION,
        embedding_function=_embeddings,
        collection_metadata={"hnsw:space": "cosine"}
    )


def reset_summary_collection():

    client = _get_client()

    try:
        client.delete_collection(SUMMARY_COLLECTION)
        print("Old pdf_summaries collection deleted.")
    except Exception:
        print("No previous pdf_summaries collection found.")

    collection = get_summary_collection()

    print("New pdf_summaries collection created.")

    return collection


# ==============================
# Index PDF Chunks
# ==============================

def index_chunks(
    chunks,
    reset=False,
    batch=256,
    collection_name=COLLECTION
):

    if not chunks:
        print("No chunks to index.")
        return 0

    vector_store = get_collection(
        collection_name=collection_name,
        reset=reset
    )

    total = len(chunks)

    for start in range(0, total, batch):

        batch_chunks = chunks[start:start + batch]

        ids = [
            chunk["id"]
            for chunk in batch_chunks
        ]

        documents = [
            chunk["text"]
            for chunk in batch_chunks
        ]

        metadatas = [
            {
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk_id": chunk["id"]
            }
            for chunk in batch_chunks
        ]

        vector_store.add_texts(
            texts=documents,
            metadatas=metadatas,
            ids=ids
        )

        print(
            f"Indexed {min(start + batch, total)}/{total}"
        )

    print(
        f"Successfully indexed {total} chunks in '{collection_name}'"
    )

    return total


# ==============================
# Save PDF Summary
# ==============================

def save_summary(source, summary):

    if not summary or not summary.strip():
        print(f"Empty summary for {source}. Not saved.")
        return False

    vector_store = get_summary_collection()

    summary_id = (
        "summary_"
        + hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()
    )

    vector_store.add_texts(
        texts=[summary],
        ids=[summary_id],
        metadatas=[
            {
                "source": source,
                "chunk_id": summary_id
            }
        ]
    )

    print(f"Summary saved: {source}")

    return True


# ==============================
# Get PDF Summary
# ==============================

def get_summary(source):

    vector_store = get_summary_collection()

    result = vector_store.get(
        where={"source": source},
        include=["documents", "metadatas"]
    )

    if not result["ids"]:
        return None

    return {
        "source": result["metadatas"][0]["source"],
        "text": result["documents"][0]
    }


# ==============================
# Search
# ==============================

def search(
    question,
    k=3,
    threshold=0.6,
    source=None,
    collection_name=COLLECTION,
    candidate_multiplier=CANDIDATE_MULTIPLIER
):

    if not question or not question.strip() or k <= 0:
        return []

    vector_store = get_collection(
        collection_name=collection_name
    )

    total_count = vector_store._collection.count()

    if total_count == 0:
        return []

    candidate_k = min(
        max(k * candidate_multiplier, 20),
        total_count
    )

    search_filter = {"source": source} if source else None

    results = vector_store.similarity_search_with_score(
        query=question,
        k=candidate_k,
        filter=search_filter
    )

    if not results:
        print("No raw retrieval results.")
        return []

    print("\n========== RAW RETRIEVAL TOP 10 ==========")
    print(f"Question: {question}")
    print(f"Candidates retrieved: {len(results)}")
    print(f"Threshold: {threshold}")

    for i, (doc, distance) in enumerate(results[:10]):

        similarity = 1.0 - float(distance)
        metadata = doc.metadata or {}

        print(
            f"Rank: {i + 1} | "
            f"ID: {metadata.get('chunk_id') or doc.id} | "
            f"Similarity: {similarity:.4f} | "
            f"Source: {metadata.get('source')} | "
            f"Page: {metadata.get('page')}"
        )

    print("===========================================\n")

    output = []
    seen_ids = set()

    for doc, distance in results:

        metadata = doc.metadata or {}
        chunk_id = metadata.get("chunk_id") or doc.id

        similarity = 1.0 - float(distance)

        if chunk_id in seen_ids:
            continue

        if similarity < threshold:
            continue

        output.append({
            "id": chunk_id,
            "text": doc.page_content,
            "source": metadata.get("source"),
            "page": metadata.get("page"),
            "score": similarity
        })

        seen_ids.add(chunk_id)

    output.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    final_results = output[:k]

    print(
        f"Results after threshold: {len(output)} | "
        f"Final returned: {len(final_results)}"
    )

    return final_results


# ==============================
# Count
# ==============================

def count():

    vector_store = get_collection()

    return vector_store._collection.count()


# ==============================
# Get All Chunks
# ==============================

def get_all_chunks(
    batch_size=1000,
    source=None,
    collection_name=COLLECTION
):

    vector_store = get_collection(
        collection_name=collection_name
    )

    all_chunks = []
    offset = 0

    while True:

        get_args = {
            "limit": batch_size,
            "offset": offset,
            "include": [
                "documents",
                "metadatas"
            ]
        }

        if source:
            get_args["where"] = {"source": source}

        res = vector_store.get(**get_args)

        if not res["ids"]:
            break

        for i in range(len(res["ids"])):

            metadata = res["metadatas"][i] or {}

            all_chunks.append({
                "id": metadata.get("chunk_id", res["ids"][i]),
                "text": res["documents"][i],
                "source": metadata.get("source"),
                "page": metadata.get("page")
            })

        offset += len(res["ids"])

    return all_chunks
   