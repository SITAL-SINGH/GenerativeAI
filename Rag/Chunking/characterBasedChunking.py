from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator='',  #chunk  based on chunk length or size only
    chunk_size = 10,
    chunk_overlap=5
)

data = TextLoader(r"C:\Users\Sital\OneDrive\Desktop\GenerativeAi\Rag\Chunking\file.txt")
docs = data.load()

#splitting
chunks = splitter.split_documents(docs)
print(len(chunks))

for chunk in chunks:
    print(chunk)
    print(chunk.page_content)
    print()
