from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
load_dotenv()

docs = [
    Document(page_content="Gradient Descent is an optimization algorithm used in Machine learning"),
    Document(page_content="Gradient Descent minimizes the loss function"),
    Document(page_content="Gradient Descent is an optimization that minimizes the loss function"),
    Document(page_content="Neural Networks use gradient descent for training"),
    Document(page_content="Support Vector machines are supervised machine learning algorithm "),

]

embeddings = HuggingFaceEmbeddings()

vectorstores = Chroma.from_documents(docs, embeddings)

similarity_retriever = vectorstores.as_retriever(search_type = "similarity", search_kwargs={"k": 3}
)
print("Similarity Search results ====================>\n")
sim_doc = similarity_retriever.invoke("What is gradient descent")
for k in sim_doc:
    print(k.page_content)


# Testing with mmr
mmr_retriver = vectorstores.as_retriever(search_type="mmr", search_kwargs={"k": 3})
print("\n\n MMR Search Results========================>\n")
for k in mmr_retriver.invoke("What is gradient Descent"):
    print(k.page_content)

