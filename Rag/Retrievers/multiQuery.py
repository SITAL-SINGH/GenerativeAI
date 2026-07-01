from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_mistralai import ChatMistralAI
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

retriever = vectorstores.as_retriever()

llm = ChatMistralAI(model_name="mistral-small-2506") #Similarity Retriever / we can use any retriever

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm

)
query = "support vector machine"


# Testing with Multi Query

print("\n\n MMR Search Results========================>\n")
docs = multi_query_retriever.invoke(query)
print(docs)
for i in docs:
    print(i.page_content)
