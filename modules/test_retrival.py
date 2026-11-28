
import sys

from pdf_utils import chunk_folder

from rag import summarize_all_pdfs

from vectoredb import (
    index_chunks,
    search,
    count,
    get_collection,
    reset_summary_collection,
    get_summary_collection
)


PDF_FOLDER = "../pdfs"


# ==============================
# Full Indexing Pipeline
# ==============================

def run_index():

    # 1. Extract PDFs and create chunks
    print("\n========== STEP 1: CHUNKING ==========")

    chunks = chunk_folder(PDF_FOLDER)

    if not chunks:
        print(f"No PDFs found in folder '{PDF_FOLDER}'")
        return

    print(f"Total chunks: {len(chunks)}")

    # 2. Index chunks using the active embedding model
    print("\n========== STEP 2: INDEXING DOCS ==========")

    total = index_chunks(
        chunks,
        reset=True
    )

    if total == 0:
        print("Chunk indexing failed or returned no chunks.")
        return

    print(f"Successfully indexed {total} chunks.")

    # 3. Delete old PDF summaries
    print("\n========== STEP 3: RESET SUMMARIES ==========")

    reset_summary_collection()

    # 4. Generate new PDF summaries and save their embeddings
    print("\n========== STEP 4: PDF SUMMARIZATION ==========")

    summary, sources = summarize_all_pdfs()

    if not sources:
        print("Warning: No PDF summaries were generated.")
        return

    print("\nPDF summarization completed.")

    print(f"PDFs summarized: {len(sources)}")

    for source in sources:
        print(f"- {source}")

    # 5. Verify both collections
    print("\n========== STEP 5: VERIFICATION ==========")

    docs_collection = get_collection()
    summaries_collection = get_summary_collection()

    docs_count = docs_collection._collection.count()
    summaries_count = summaries_collection._collection.count()

    print(f"Chunks in docs: {docs_count}")
    print(f"Summaries in pdf_summaries: {summaries_count}")

    print("\n========== INDEXING PIPELINE COMPLETED ==========")


# ==============================
# Search
# ==============================

def run_search():

    n = count()

    print(f"Chunks in the database: {n}")

    if n == 0:
        print(
            "The database is empty. "
            "Run: uv run python test_retrival.py index"
        )
        return

    while True:

        q = input("\nQuestion (or q to quit): ").strip()

        if q.lower() == "q":
            break

        if not q:
            continue

        results = search(q, k=5)

        for r in results:

            print(
                f"\n[{r['score']:.3f}] "
                f"{r['source']} p.{r['page']}"
            )

            print(
                r["text"][:300].replace("\n", " "),
                "..."
            )


# ==============================
# Show Specific Chunks
# ==============================

def show_chunks():

    collection = get_collection()

    chunk_ids = [
        "coralina_island_guide_p3_c1",
        "coralina_island_guide_p50_c0",
        "coralina_island_guide_p8_c0"
    ]

    results = collection.get(
        ids=chunk_ids,
        include=[
            "documents",
            "metadatas"
        ]
    )

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    if not results["ids"]:
        print("No matching chunks found.")
        return

    for chunk_id, document, metadata in zip(
        results["ids"],
        documents,
        metadatas
    ):

        print("\n" + "=" * 80)

        print(f"CHUNK ID: {chunk_id}")

        print(f"METADATA: {metadata}")

        print("-" * 80)

        print(document)


# ==============================
# Show PDF Summaries
# ==============================

def show_summaries():

    collection = get_summary_collection()

    results = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    if not results["ids"]:
        print("No PDF summaries found.")
        return

    for summary_id, document, metadata in zip(
        results["ids"],
        results["documents"],
        results["metadatas"]
    ):

        print("\n" + "=" * 80)

        print(f"SUMMARY ID: {summary_id}")

        print(f"SOURCE: {metadata.get('source')}")

        print("-" * 80)

        print(document)


# ==============================
# Main
# ==============================

if __name__ == "__main__":

    if len(sys.argv) > 1:

        command = sys.argv[1].lower()

        if command == "index":
            run_index()

        elif command == "show_chunks":
            show_chunks()

        elif command == "show_summaries":
            show_summaries()

        else:
            print("Unknown command.")

            print(
                "Available commands: "
                "index, show_chunks, show_summaries"
            )

    else:
        run_search()