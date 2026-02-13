import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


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
        @st.cache_resource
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

            embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDIGS_MODEL
            )

            return FAISS.from_texts(chunks, embeddings)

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
                answer = chain.invoke(question)
                st.write(answer)
