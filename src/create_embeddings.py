from langchain_huggingface import HuggingFaceEmbeddings
from chunk_documents import split_documents
from load_documents import load_all_documents


def create_embeddings():
    documents = load_all_documents()
    chunks = split_documents(documents)

    print(f"Creating embeddings for {len(chunks)} chunks...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return chunks, embeddings


if __name__ == "__main__":
    chunks, embeddings = create_embeddings()

    print("\nEmbedding model loaded successfully.")
    print(f"Number of chunks: {len(chunks)}")

    # Test the embedding model with the first chunk
    vector = embeddings.embed_query(chunks[0].page_content)

    print(f"Embedding vector dimension: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")