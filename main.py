import os
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load API key
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GROQ_API_KEY")

# Page settings
st.set_page_config(
    page_title="AI Knowledge Base",
    page_icon="📚",
    layout="wide"
)

# Header
st.title("📚 AI-Powered Knowledge Base")
st.caption("Your intelligent assistant for PDF documents")
st.divider()

# API check
if not api_key:
    st.error("Groq API key not found. Please check your .env file.")
    st.stop()

# AI model
llm = ChatGroq(
    api_key=api_key,
    model="openai/gpt-oss-120b",
    temperature=0
)

# Embedding model
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = get_embeddings()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []

# Sidebar
with st.sidebar:

    st.title("📂 Knowledge Base")
    st.write("Upload multiple PDF documents.")

    uploaded_files = st.file_uploader(
        "Choose PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.info(f"{len(uploaded_files)} PDF(s) selected")

        if st.button("⚙️ Process PDFs", use_container_width=True):

            try:
                with st.spinner("Processing PDF documents..."):

                    pdf_folder = Path(__file__).parent / "pdfs"
                    pdf_folder.mkdir(exist_ok=True)

                    all_documents = []

                    for uploaded_file in uploaded_files:

                        pdf_path = pdf_folder / uploaded_file.name

                        with open(pdf_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())

                        loader = PyPDFLoader(str(pdf_path))
                        documents = loader.load()

                        # Add source filename to metadata
                        for doc in documents:
                            doc.metadata["source"] = uploaded_file.name

                        all_documents.extend(documents)

                    # Split documents
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )

                    chunks = splitter.split_documents(all_documents)

                    db_path = str(
                        Path(__file__).parent / "chroma_db"
                    )

                    # Create fresh vector database
                    vectorstore = Chroma.from_documents(
                        documents=chunks,
                        embedding=embeddings,
                        collection_name="knowledge_base",
                        persist_directory=db_path
                    )

                    st.session_state.vectorstore = vectorstore

                    st.session_state.pdf_names = [
                        file.name for file in uploaded_files
                    ]

                    st.session_state.messages = []

                st.success("All PDFs processed successfully!")

            except Exception as e:
                st.error(f"PDF processing error: {e}")

    st.divider()

    st.subheader("📄 Current Documents")

    if st.session_state.pdf_names:

        for pdf_name in st.session_state.pdf_names:
            st.success(f"📄 {pdf_name}")

        st.write("Documents are ready!")

    else:
        st.info("No PDFs processed yet.")

    st.divider()

    st.caption("Powered by Groq, LangChain and Streamlit")

# Main section
if st.session_state.vectorstore is not None:

    st.subheader("💬 Chat with your PDFs")

    st.write(
        "Ask questions about your documents "
        "and get AI answers with source pages."
    )

    # Clear chat button
    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant" and "sources" in message:

                with st.expander("📄 View Sources"):

                    for source in message["sources"]:
                        st.write(source)

    # Chat input
    question = st.chat_input("Ask a question about your PDFs...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDFs and generating answer..."):

                try:
                    # Retrieve relevant PDF chunks
                    results = st.session_state.vectorstore.similarity_search(
                        question,
                        k=4
                    )

                    # Build context with source information
                    context_parts = []

                    for i, doc in enumerate(results, start=1):

                        file_name = Path(
                            doc.metadata.get("source", "Unknown")
                        ).name

                        page_number = doc.metadata.get("page", 0) + 1

                        context_parts.append(
                            f"""
Source {i}
PDF File: {file_name}
Page Number: {page_number}
Content:
{doc.page_content}
"""
                        )

                    context = "\n\n".join(context_parts)

                    prompt = f"""
You are an AI Knowledge Base assistant.

Answer the question using ONLY the provided PDF context.

If the answer is not available in the PDFs,
say:
"The information is not available in the uploaded documents."

Do not invent facts.
Give a clear and simple answer.

PDF Context:
{context}

User Question:
{question}

Answer:
"""

                    response = llm.invoke(prompt)
                    answer = response.content

                    # Collect unique source citations
                    unique_sources = []

                    for doc in results:

                        file_name = Path(
                            doc.metadata.get("source", "Unknown")
                        ).name

                        page_number = doc.metadata.get("page", 0) + 1

                        source = f"📄 {file_name} | 📑 Page {page_number}"

                        if source not in unique_sources:
                            unique_sources.append(source)

                    # Display answer
                    st.markdown(answer)

                    # Display citations
                    with st.expander("📄 View Sources"):

                        if unique_sources:

                            for source in unique_sources:
                                st.write(source)

                        else:
                            st.write("No source information available.")

                    # Save answer and citations in chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": unique_sources
                    })

                except Exception as e:
                    st.error(f"Answer generation error: {e}")

else:

    st.info("👈 Upload PDFs from the sidebar to get started.")

    st.markdown("### How it works")

    st.write("1. Upload multiple PDF documents.")
    st.write("2. Click Process PDFs.")
    st.write("3. Ask questions about the documents.")
    st.write("4. Get AI answers with source pages.")
    st.write("5. Clear chat anytime using Clear Chat button.")