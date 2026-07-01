from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 400,
    chunk_overlap=0
)

data = TextLoader(r"Rag/DocumentLoader/notes.txt")
docs = data.load()

#splitting
chunks = splitter.split_documents(docs)
print(len(chunks))

for chunk in chunks:
    print(chunk)
    print(chunk.page_content)
    print()
