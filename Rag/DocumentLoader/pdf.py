from langchain_community.document_loaders import PyPDFLoader


data = PyPDFLoader(r"C:\Users\Sital\OneDrive\Desktop\GenerativeAi\Rag\DocumentLoader\GRU.pdf")
docs = data.load()
print(docs)