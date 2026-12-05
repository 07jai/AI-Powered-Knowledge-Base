AI-Powered Knowledge Base

Project Description

AI-Powered Knowledge Base is a PDF-based question-answering application developed using Python, Streamlit, LangChain, and Groq AI.

The application allows users to upload multiple PDF documents and ask questions based on their content. It retrieves relevant information and generates AI-powered answers with source citations.

Features

- Multiple PDF upload
- PDF text extraction
- AI-powered question answering
- Source citations with PDF name and page number
- Chat history
- Clear chat option

Technologies Used

- Python
- Streamlit
- LangChain
- Groq AI
- ChromaDB
- HuggingFace Embeddings
- PyPDF

Installation

1. Clone the repository.

2. Install the required libraries:

pip install -r requirements.txt

3. Create a .env file and add your Groq API key:

GROQ_API_KEY=your_groq_api_key

4. Run the application:

python -m streamlit run main.py

Working Process

1. Upload PDF documents.
2. Extract and split PDF text.
3. Generate text embeddings.
4. Store embeddings in ChromaDB.
5. Retrieve relevant information.
6. Generate answers using Groq AI.
7. Display answers with source citations.

Conclusion

This project demonstrates how Artificial Intelligence and Retrieval-Augmented Generation (RAG) can be used to build an intelligent document question-answering system.
