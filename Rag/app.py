import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
import tiktoken
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import httpx

from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

load_dotenv()

st.set_page_config(page_title="RAG Research Assistant", page_icon="📚", layout="wide")

# ------------------------------
# Safe token limit for context
# ------------------------------
MAX_CONTEXT_TOKENS = 4000  # Conservative limit to avoid 503 errors

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Estimate token count using tiktoken."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

def truncate_context(context: str, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    """Truncate context to fit within max_tokens."""
    if count_tokens(context) <= max_tokens:
        return context
    # Simple truncation – split and keep first part that fits
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(context)
    truncated_tokens = tokens[:max_tokens]
    return enc.decode(truncated_tokens)

# ------------------------------
# Retry wrapper for Mistral calls
# ------------------------------
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(httpx.HTTPStatusError),
    reraise=True
)
def invoke_with_retry(llm, prompt):
    """Call LLM with retry on 5xx errors."""
    return llm.invoke(prompt)

# ------------------------------
# Initialise Models & Vector Store
# ------------------------------
@st.cache_resource
def init_models():
    llm = ChatMistralAI(model="mistral-small-2506", temperature=0.7)
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    
    persist_dir = "Chroma_db"
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings
        )
    else:
        vector_store = None
    
    return llm, embeddings, vector_store

llm, embeddings, vector_store = init_models()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = vector_store

# ------------------------------
# Helper Functions (unchanged)
# ------------------------------
def process_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    os.unlink(tmp_path)
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    return chunks

def add_to_vector_store(chunks):
    if st.session_state.vector_store is None:
        st.session_state.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory="Chroma_db"
        )
    else:
        st.session_state.vector_store.add_documents(chunks)

def get_retriever():
    if st.session_state.vector_store is None:
        return None
    return st.session_state.vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.4}
    )

# ------------------------------
# Prompt Template
# ------------------------------
prompt_template = ChatPromptTemplate.from_messages([
    ("system", '''You are a professional research summarizing assistant.
    
Use only the provided context to answer the question.

If the answer is not present in the context, say: "I could not find the answer in the document."
Format answers in a structured and well-defined way. Reference the context, do not repeat it verbatim.'''),
    ("human", '''
Context:
{context}

Question:
{question}
''')
])

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("📚 RAG Research Assistant")
st.markdown("Upload PDF documents and ask questions about their content.")

with st.sidebar:
    st.header("📄 Document Management")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="Upload one or more PDFs. They will be chunked and added to the knowledge base."
    )
    
    if uploaded_files:
        with st.spinner("Processing PDFs..."):
            for uploaded_file in uploaded_files:
                chunks = process_pdf(uploaded_file)
                add_to_vector_store(chunks)
                st.success(f"✅ Added: {uploaded_file.name}")
    
    st.divider()
    if st.session_state.vector_store is not None:
        try:
            collection_count = st.session_state.vector_store._collection.count()
            st.metric("Documents in Knowledge Base", collection_count)
        except:
            st.info("Knowledge base is ready.")
    else:
        st.warning("No documents indexed yet. Upload a PDF to begin.")

col1, col2 = st.columns([3, 1])
with col1:
    st.subheader("💬 Ask a Question")
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the key findings of the research?",
        key="question_input"
    )

if question:
    retriever = get_retriever()
    if retriever is None:
        st.error("Please upload at least one PDF document before asking questions.")
    else:
        with st.spinner("Searching and generating answer..."):
            # Retrieve relevant documents
            docs = retriever.invoke(question)
            raw_context = "\n\n".join([doc.page_content for doc in docs])
            
            # Truncate context to avoid API overflow
            safe_context = truncate_context(raw_context, max_tokens=MAX_CONTEXT_TOKENS)
            if len(safe_context) < len(raw_context):
                st.info("⚠️ Context was trimmed to fit the model's safe token limit.")
            
            # Prepare prompt
            final_prompt = prompt_template.invoke({
                "context": safe_context,
                "question": question
            })
            
            # Invoke with retry and error handling
            try:
                response = invoke_with_retry(llm, final_prompt)
                st.markdown("### 📝 Answer")
                st.markdown(response.content)
            except httpx.HTTPStatusError as e:
                st.error(f"❌ Mistral API error: {e.response.status_code} – {e.response.text}")
                st.info("Try asking a more specific question or reduce the document size.")
            except Exception as e:
                st.error(f"❌ An unexpected error occurred: {str(e)}")
            
            # Show retrieved context
            with st.expander("🔍 View Retrieved Context"):
                for i, doc in enumerate(docs, 1):
                    st.markdown(f"**Chunk {i}** (source: {doc.metadata.get('source', 'unknown')})")
                    st.text(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))
                    st.divider()

st.markdown("---")
st.caption("Powered by Mistral AI · ChromaDB · LangChain")