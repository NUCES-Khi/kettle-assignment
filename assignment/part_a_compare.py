"""Part A: five test questions, whole-file retrieval vs section chunks, same top_k."""
import chromadb

from server.chunking import CHUNK_COLLECTION
from server.config import CONFIG
from server.indexer import EMBEDDING_FUNCTION, index_documents

TOP_K = 3
# (question, expected file, a phrase that must be in the retrieved text)
TESTS = [
    ("Which day of the week are you shut?", "hours_access.txt", "We are closed every Wednesday"),
    ("How much does a cinnamon roll cost?", "menu_food.txt", "Cinnamon roll - $3.10"),
    ("Where can I leave my bicycle?", "hours_access.txt", "rack beside the green door"),
    ("Is there a seat for my toddler?", "faq.txt", "two high chairs"),
    ("Where does the cafe's name come from?", "story.txt", "grandmother's house in Cork"),
    # Semantic search example: shares almost no keywords with the answer.
    ("A hot beverage that will not keep me awake tonight", "menu_drinks.txt", "caffeine free"),
]


def run(collection, question, expected_file, phrase):
    r = collection.query(query_texts=["query: " + question], n_results=TOP_K)
    docs, metas, dists = r["documents"][0], r["metadatas"][0], r["distances"][0]
    rank = next((i + 1 for i, (d, m) in enumerate(zip(docs, metas))
                 if m["source"] == expected_file and phrase in d), None)
    for d, m, dist in zip(docs, metas, dists):
        print(f"    {dist:.3f}  {m['source']}  {m.get('section', '(whole file)')}")
    chars = sum(len(d.removeprefix("passage: ")) for d in docs)
    print(f"    answer found at rank: {rank or 'NOT IN TOP ' + str(TOP_K)} | context sent: {chars} chars")
    return rank, chars


def main():
    index_documents(CONFIG["documents_path"], CONFIG["chroma_path"])
    client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
    names = {"BEFORE (whole files)": "documents", "AFTER (section chunks)": CHUNK_COLLECTION}
    totals = {label: [0, 0, 0] for label in names}  # top-1 hits, top-k hits, chars
    for question, expected, phrase in TESTS:
        print(f"\nQuestion: {question}\n  expected: {expected}")
        for label, name in names.items():
            print(f"  {label}")
            collection = client.get_collection(name, embedding_function=EMBEDDING_FUNCTION)
            rank, chars = run(collection, question, expected, phrase)
            totals[label][0] += rank == 1
            totals[label][1] += rank is not None
            totals[label][2] += chars
    n = len(TESTS)
    print("\n=== SUMMARY ===")
    for label, (top1, topk, chars) in totals.items():
        print(f"{label:24} top-1: {top1}/{n}  top-{TOP_K}: {topk}/{n}  average context: {chars // n} chars")


if __name__ == "__main__":
    main()