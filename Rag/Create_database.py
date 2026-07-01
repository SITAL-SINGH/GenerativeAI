from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
load_dotenv()

# load file
data = PyPDFLoader("Rag/deeplearn.pdf")
docs = data.load()

# Chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)

#Creating the embeddings
embed = MistralAIEmbeddings(
    model="mistral-embed"
)

#Vector store
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embed,
    persist_directory="Chroma_db"

)

