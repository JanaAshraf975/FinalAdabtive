
from vectoredb import (
    get_collection,
    count,
    search,
    get_all_chunks
)

print("\n========== TEST 1: CONNECT TO CHROMA ==========")

collection = get_collection()
print("Collection connected successfully!")

print("\n========== TEST 2: COUNT ==========")

total = count()
print("Total chunks:", total)

print("\n========== TEST 3: GET ALL CHUNKS ==========")

chunks = get_all_chunks(batch_size=10)
print("Retrieved chunks:", len(chunks))

if chunks:
    print("First chunk:", chunks[0])

print("\n========== TEST 4: SEARCH ==========")

results = search(
    question="What is the main topic of the documents?",
    k=3,
    threshold=0.0
)

print("Number of results:", len(results))

for i, result in enumerate(results, 1):
    print(f"\nResult {i}")
    print("ID:", result["id"])
    print("Source:", result["source"])
    print("Score:", result["score"])
    print("Text:", result["text"][:200])

print("\n========== ALL TESTS COMPLETED ==========")
