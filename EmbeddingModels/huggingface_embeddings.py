from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
texts = ["hello my name is sital prakash singh", "I like to study new things", "I love beautiful girls very much"]
vectors = embeddings.embed_documents(texts)

print(vectors)