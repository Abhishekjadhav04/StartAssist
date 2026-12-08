from pathlib import Path

from langchain_community.vectorstores import FAISS
from create_embeddings import create_embeddings


VECTOR_STORE_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "vector_store"
)


def create_vector_store():
    chunks, embeddings = create_embeddings()

    print(f"\nCreating FAISS vector store from {len(chunks)} chunks...")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(VECTOR_STORE_DIR))

    print(f"FAISS vector store saved to: {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    create_vector_store()