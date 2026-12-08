\# StartAssist – AI-Powered Startup Schemes \& Subsidy Assistant



StartAssist is an AI-powered Retrieval-Augmented Generation (RAG) application designed to help users explore and understand government startup schemes, funding opportunities, subsidies, and entrepreneurship policies.



The application uses document retrieval and Google's Gemini AI to provide responses based on a collection of startup-related policy documents and scheme guidelines.



\## Key Features



\- \*\*AI-Powered Question Answering:\*\* Ask questions about startup schemes and government policies using natural language.

\- \*\*Retrieval-Augmented Generation (RAG):\*\* Retrieves relevant information from the available knowledge documents before generating responses.

\- \*\*FAISS Vector Search:\*\* Uses vector similarity search to retrieve relevant document content.

\- \*\*PDF-Based Knowledge Base:\*\* Processes government policies, startup funding guidelines, and subsidy-related documents.

\- \*\*Gemini AI Integration:\*\* Uses Google's Gemini models to generate contextual responses.

\- \*\*Interactive Interface:\*\* Provides a user-friendly interface through Streamlit.



\## Technology Stack



| Component | Technologies |

|---|---|

| Programming Language | Python |

| Frontend / Interface | Streamlit |

| LLM | Google Gemini |

| RAG Framework | LangChain |

| Vector Database | FAISS |

| Embeddings | Sentence Transformers |

| Document Processing | PyPDF |

| Environment Management | Python-dotenv |



\## Project Structure



```text

StartAssist/

│

├── .streamlit/

│   └── config.toml

│

├── app.py

│

├── data/

│   ├── documents/

│   └── vector\_store/

│       ├── index.faiss

│       └── index.pkl

│

├── src/

│   ├── .env.example

│   ├── chunk\_documents.py

│   ├── create\_embeddings.py

│   ├── create\_vector\_store.py

│   ├── load\_documents.py

│   ├── rag\_pipeline.py

│   ├── test\_retrieval.py

│   ├── requirements.txt

│   └── ...

│

└── README.md

```



\## How It Works



1\. \*\*Document Loading:\*\* PDF documents containing startup schemes, policies, and funding guidelines are loaded.

2\. \*\*Text Chunking:\*\* The extracted text is divided into smaller chunks for efficient retrieval.

3\. \*\*Embedding Generation:\*\* Sentence Transformers converts text chunks into numerical vector representations.

4\. \*\*Vector Storage:\*\* The generated embeddings are stored in a FAISS vector store.

5\. \*\*Similarity Search:\*\* When a user asks a question, relevant document chunks are retrieved using vector similarity search.

6\. \*\*Response Generation:\*\* Retrieved context is passed to Gemini AI to generate a relevant response.



\## Installation and Setup



\### 1. Clone the Repository



```bash

git clone https://github.com/Abhishekjadhav04/StartAssist.git

cd StartAssist

```



\### 2. Create a Virtual Environment



```bash

python -m venv venv

```



Activate it on Windows:



```bash

venv\\Scripts\\activate

```



\### 3. Install Dependencies



```bash

pip install -r src/requirements.txt

```



\### 4. Configure the Gemini API Key



Create a `.env` file inside the `src` directory.



Use the following format:



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key\_here

```



Replace the placeholder with your own Gemini API key.



\*\*Important:\*\* Never upload your actual API key or `.env` file to GitHub.



\### 5. Run the Application



```bash

streamlit run app.py

```



The application will open in your browser.



\## Knowledge Base



The project uses government and startup-related documents covering areas such as:



\- Startup India Seed Fund Scheme

\- Credit Guarantee Scheme for Startups

\- MUDRA Loan Scheme

\- NIDHI Seed Support Program

\- NIDHI PRAYAS

\- Maharashtra Startup and Entrepreneurship Policy

\- Maharashtra AI Policy

\- RKVY-RAFTAAR

\- Other startup funding and subsidy guidelines



\## Future Enhancements



\- Expand the knowledge base with additional government schemes and policies.

\- Improve retrieval accuracy and response relevance.

\- Add source citations and document references to generated answers.

\- Introduce advanced retrieval techniques for better contextual understanding.

\- Enhance the user interface and user experience.



\## Author



\*\*Abhishek Jadhav\*\*



GitHub: https://github.com/Abhishekjadhav04



\---



\*StartAssist – Making startup schemes and government funding information easier to understand through AI.\*

