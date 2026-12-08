from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


# Path to the folder containing government scheme PDFs
DOCUMENTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "documents"
)


def load_all_documents():
    documents = []

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()

        # Add the original PDF filename to metadata
        for doc in docs:
            doc.metadata["source_file"] = pdf_path.name

        documents.extend(docs)

    return documents


if __name__ == "__main__":
    documents = load_all_documents()

    print(f"\nTotal pages loaded: {len(documents)}")

    if documents:
        print("\nFirst document metadata:")
        print(documents[0].metadata)

        print("\nFirst 500 characters:")
        print(documents[0].page_content[:500])