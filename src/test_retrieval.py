from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# Vector Store Path
# ============================================================

VECTOR_STORE_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "vector_store"
)


# ============================================================
# Load FAISS Vector Store
# ============================================================

def load_vector_store():
    """Load the existing FAISS vector store."""

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.load_local(
        str(VECTOR_STORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


# ============================================================
# Test Retrieval
# ============================================================

def test_retrieval(query, k=3):
    """
    Retrieve the top-k most relevant document chunks
    for the given query.
    """

    vector_store = load_vector_store()

    results = vector_store.similarity_search(
        query,
        k=k
    )

    print("\n" + "=" * 80)
    print("STARTASSIST RETRIEVAL TEST")
    print("=" * 80)

    print("\nQuery:")
    print(query)

    print(f"\nRetrieved documents: {len(results)}")

    for i, document in enumerate(results, start=1):

        source = document.metadata.get(
            "source_file",
            "Unknown"
        )

        page = document.metadata.get(
            "page",
            "Unknown"
        )

        # LangChain page numbers are 0-based.
        # Convert to normal PDF page numbering for display.
        if isinstance(page, int):
            display_page = page + 1
        else:
            display_page = page

        print("\n" + "-" * 80)
        print(f"RESULT {i}")
        print("-" * 80)

        print("\nSource:")
        print(source)

        print("\nPage:")
        print(display_page)

        print("\nContent:")
        print(document.page_content[:1500])


# ============================================================
# Main Program
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 80)
    print("STARTASSIST - RETRIEVAL TEST")
    print("=" * 80)

    print("\nEnter your question to test FAISS retrieval.")
    print("Press Ctrl+C to exit.")

    query = input("\nEnter your question: ").strip()

    if not query:
        print("\nError: Question cannot be empty.")
    else:
        test_retrieval(
            query=query,
            k=3
        )