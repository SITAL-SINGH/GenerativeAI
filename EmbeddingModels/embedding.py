from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()


# Open ai
# embeddings= OpenAIEmbeddings(
#     model= 'text-embedding-3-large',
#     dimensions=20
# )
# vector = embeddings.embed_query("hello, my name is sital singh")
# print(vector)


#gemini
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    dimensions=10
)
vector = embeddings.embed_query("hello my name is sital")
print(vector)