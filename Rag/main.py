from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
load_dotenv()

# Initializing the model
model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.7
)

#Creating the embeddings
embed = MistralAIEmbeddings(
    model="mistral-embed"
)

#initailizing the vecotr store
VecotorStore = Chroma(
    persist_directory="Chroma_db",
    embedding_function=embed
)

# Retriever
retriever = VecotorStore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.4

    }
)

#Prompt Template
template = ChatPromptTemplate.from_messages([
    ("system", '''You are a professional research summarizing assistnant.  
     
     Use only the provide context to answer the question.
     
     If answer is not present in the context then say: "I could not find the answer in the document" 
     format answers it in strucured and well defined way. Give answer by refrencing the context provided not the same.'''),
    ("human", '''
    Context:
    {context}
     
     Question:
     {question}
''')
])


print("Welcome to the Rag Research System\n")
print("="*50+"\n")

print("---------------Prese 0 to Exit the system-------------------\n")
while(True):
    quest = input("\nQuestion: ")
    if quest ==  "0":
        print("----------------Exited the Sytem------------------------/n")
        break

    docs = retriever.invoke(quest)
    context = "\n".join([doc.page_content for doc in docs])
    print(context)
    #Final Prompt
    final_prompt = template.invoke({
        "context":context,
        "question":quest
    })
    response = model.invoke(final_prompt)

    print("\nResponse: ", response.content)