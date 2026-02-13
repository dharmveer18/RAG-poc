import os
# from dotenv import load_dotenv

# load_dotenv()  # Load variables from .env file

# os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import Neo4jVector

GROQ_MODEL = "llama-3.1-8b-instant"
EMBEDDIGS_MODEL ="all-MiniLM-L6-v2"
CHUNK_SIZE=800
CHUNK_OVERLAP=100
TEMPERATURE=0
# ---------------- UI CONFIG ----------------

st.set_page_config(page_title="RAGbot", layout="centered")
st.title("💬 Chat, PDF & Graph RAG")

mode = st.radio(
    "Choose Mode",
    ["Simple Chat", "Chat with PDF"],
    index=None,
    horizontal=True
)

# ---------------- SIMPLE CHAT ----------------
if mode == "Simple Chat":
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=TEMPERATURE
    )

    user_input = st.text_input("Ask anything")

    if user_input:
        with st.spinner("Thinking..."):
            response = llm.invoke(user_input)
            st.write(response.content)

# ---------------- PDF CHAT ----------------
if mode == "Chat with PDF":
    file = st.file_uploader("Upload a PDF", type="pdf")

    if file:
        def build_vector_store(uploaded_file):
            reader = PdfReader(uploaded_file)
            text = "".join(
                page.extract_text() or "" for page in reader.pages
            )

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP
            )
            chunks = splitter.split_text(text)

            embeddings = HuggingFaceEmbeddings(model_name=EMBEDDIGS_MODEL)
            
            return Neo4jVector.from_texts(
                chunks,
                embeddings,
                url=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                username=os.getenv("NEO4J_USER", "neo4j"),
                password=os.getenv("NEO4J_PASS", "password"),
                index_name="pdf_chunks"
            )

        vector_store = build_vector_store(file)
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})

        llm = ChatGroq(
            model=GROQ_MODEL,
            temperature=0
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer ONLY using the context below. "
                "If the answer is not in the document, say 'I don't know.'\n\n{context}"
            ),
            ("human", "{question}")
        ])

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        question = st.text_input("Ask a question about the PDF")

        if question:
            with st.spinner("Searching document..."):
                # Step 1: Vector Search
                st.write("🔎 **Vector Search Results:**")
                retrieved_docs = retriever.invoke(question)
                for i, doc in enumerate(retrieved_docs, 1):
                    st.write(f"**Chunk {i}:** {doc.page_content[:200]}...")
                
                # Step 2: Format context
                context = format_docs(retrieved_docs)
                st.write("📋 **Formatted Context:**")
                st.write(context[:500] + "..." if len(context) > 500 else context)
                
                # Step 3: Build prompt
                st.write("💬 **Prompt Sent to LLM:**")
                st.write(f"System: Answer ONLY using the context below...")
                st.write(f"Question: {question}")
                
                # Step 4: Get LLM response
                answer = chain.invoke(question)
                st.write("✅ **LLM Response:**")
                st.write(answer)
