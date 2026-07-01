from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
load_dotenv()

#Generating Document
docs = [
    Document(page_content="I am an artificial intelligence", metadata={"source" : "AI"}),
    Document(page_content="The protagonist suffers a brain mutation due to a chance event. Starting from a street stall, he gradually develops and expands his business, eventually buying an island at sea to establish his own country and slowly building it into a powerful nation...", metadata={"source" : "Novel"}),
    Document(page_content="I am Sital Prakash Singh", metadata={"source" : "Protagonist"})
]

emb = MistralAIEmbeddings(
    model="mistral-embed"
)
vectorStore = Chroma.from_documents(
    documents=docs,
    embedding=emb,
    persist_directory="chroma_db"

)
result = vectorStore.similarity_search("who is the protagonist",k=2)
print(result)