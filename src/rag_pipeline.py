import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


# ============================================================
# Load environment variables
# ============================================================

load_dotenv()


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
# Create Gemini LLM
# ============================================================

def create_llm():
    """Create the Gemini language model."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in .env file."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        google_api_key=api_key,
        temperature=0
    )

    return llm


# ============================================================
# Generate Answer
# ============================================================

def generate_answer(question, llm):
    """
    Retrieve relevant documents from FAISS
    and generate a grounded answer using Gemini.
    """

    # --------------------------------------------------------
    # Load vector store
    # --------------------------------------------------------

    vector_store = load_vector_store()

    # --------------------------------------------------------
    # Retrieve top 3 relevant chunks
    # --------------------------------------------------------

    results = vector_store.similarity_search(
        question,
        k=3
    )

    # --------------------------------------------------------
    # Build context
    # --------------------------------------------------------

    context_parts = []

    for document in results:

        source = document.metadata.get(
            "source_file",
            "Unknown"
        )

        page = document.metadata.get(
            "page",
            "Unknown"
        )

        # Convert LangChain's 0-based page number
        # into normal PDF page numbering.
        if isinstance(page, int):
            display_page = page + 1
        else:
            display_page = page

        context_parts.append(
            f"Source: {source}\n"
            f"Page: {display_page}\n"
            f"Content:\n{document.page_content}"
        )

    context = "\n\n---\n\n".join(
        context_parts
    )

    # --------------------------------------------------------
    # StartAssist Prompt
    # --------------------------------------------------------

    prompt = f"""
You are StartAssist, an AI assistant that helps Indian startups
understand government schemes.

Use ONLY the information provided in the context below.

Do not use your general knowledge to add information.

If the answer cannot be found in the provided context, clearly say:

"Information not found in the available documents."

Do not invent eligibility criteria, funding amounts, deadlines,
benefits, or application procedures.

When answering:

1. Give a clear and concise answer.

2. Mention the relevant government scheme or policy.

3. Include the source document and page number when possible.

4. If the documents may not represent the latest information,
   advise the user to verify the information on the official
   government portal.

5. When the user asks which scheme is suitable for them,
   compare the user's information with the eligibility,
   purpose, and requirements stated in the provided context.

6. Do not automatically declare a scheme suitable just because
   some information matches.

7. Classify the result as one of:

   - Potentially suitable
   - Not suitable based on available information
   - Cannot determine from available documents

8. Clearly explain which user conditions are satisfied and
   which conditions cannot be determined from the documents.

9. If important information about the user's business or
   eligibility is missing, explicitly mention what information
   is needed instead of assuming it.

10. If the user describes a business but the retrieved scheme
    applies only to a specific sector or type of activity,
    clearly explain that limitation.

11. Do not infer missing facts about the user's business,
    location, startup status, gender, category, incorporation
    date, or other eligibility conditions.

12. For personalized recommendations, separate:

    - Information provided by the user
    - Eligibility conditions found in the documents
    - Conditions that cannot yet be determined

Context:

{context}

User Question:

{question}
"""

    # --------------------------------------------------------
    # Call Gemini with improved error handling
    # --------------------------------------------------------

    max_retries = 3

    for attempt in range(1, max_retries + 1):

        try:

            response = llm.invoke(prompt)

            content = response.content

            # Gemini/LangChain may return content
            # as a list of structured blocks.
            if isinstance(content, list):

                text_parts = []

                for item in content:

                    if (
                        isinstance(item, dict)
                        and item.get("type") == "text"
                    ):
                        text_parts.append(
                            item.get("text", "")
                        )

                content = "\n".join(
                    text_parts
                )

            return content, results

        except Exception as error:

            error_message = str(error)
            error_lower = error_message.lower()

            # ------------------------------------------------
            # 429 - Rate limit / quota exceeded
            # ------------------------------------------------

            if (
                "429" in error_message
                or "resource_exhausted" in error_lower
                or "rate limit" in error_lower
                or "quota" in error_lower
            ):

                print(
                    "\nGemini API rate limit or quota exceeded."
                )

                return (
                    "The AI service has temporarily reached "
                    "its usage limit. Please wait and try "
                    "again later.",
                    results
                )

            # ------------------------------------------------
            # 404 - Model or API configuration problem
            # ------------------------------------------------

            if (
                "404" in error_message
                or "not found" in error_lower
                or "model not found" in error_lower
            ):

                print(
                    "\nGemini model or API configuration error."
                )

                return (
                    "The AI model is currently unavailable. "
                    "Please check the Gemini model configuration.",
                    results
                )

            # ------------------------------------------------
            # 503 - Temporary service availability problem
            # ------------------------------------------------

            temporary_error = (
                "503" in error_message
                or "unavailable" in error_lower
                or "high demand" in error_lower
                or "temporarily" in error_lower
                or "service unavailable" in error_lower
            )

            if temporary_error and attempt < max_retries:

                wait_time = attempt * 5

                print(
                    "\nGemini is temporarily unavailable."
                )

                print(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

                continue

            # ------------------------------------------------
            # Other errors
            # ------------------------------------------------

            print(
                "\nGemini request failed."
            )

            print(
                f"Error: {error_message}"
            )

            return (
                "The AI generation service is currently "
                "unavailable. Please try again later.",
                results
            )

    # --------------------------------------------------------
    # Final fallback
    # --------------------------------------------------------

    return (
        "The AI generation service is currently "
        "unavailable. Please try again later.",
        results
    )


# ============================================================
# Main Program
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("STARTASSIST - RAG PIPELINE")
    print("=" * 70)

    question = input(
        "\nEnter your question: "
    ).strip()

    if not question:

        print(
            "\nError: Question cannot be empty."
        )

    else:

        try:

            # ------------------------------------------------
            # Create Gemini model
            # ------------------------------------------------

            llm = create_llm()

            # ------------------------------------------------
            # Generate grounded answer
            # ------------------------------------------------

            answer, retrieved_documents = generate_answer(
                question,
                llm
            )

            # ------------------------------------------------
            # Display answer
            # ------------------------------------------------

            print("\n" + "=" * 70)
            print("STARTASSIST ANSWER")
            print("=" * 70)

            print(answer)

            # ------------------------------------------------
            # Display retrieved sources
            # ------------------------------------------------

            print("\n" + "=" * 70)
            print("RETRIEVED SOURCES")
            print("=" * 70)

            for i, document in enumerate(
                retrieved_documents,
                start=1
            ):

                source = document.metadata.get(
                    "source_file",
                    "Unknown"
                )

                page = document.metadata.get(
                    "page",
                    "Unknown"
                )

                if isinstance(page, int):
                    display_page = page + 1
                else:
                    display_page = page

                print(
                    f"{i}. {source} "
                    f"(Page {display_page})"
                )

        except Exception as error:

            print(
                "\nAn unexpected error occurred:"
            )

            print(error)