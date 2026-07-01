from langchain_community.document_loaders import TextLoader


#loading the text file
load_text = TextLoader(r"C:\Users\Sital\OneDrive\Desktop\GenerativeAi\Rag\DocumentLoader\notes.txt", encoding="utf-8")

docs = load_text.load()
print(docs[0].page_content)