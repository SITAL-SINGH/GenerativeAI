from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-R1",
    temperature = 0.7
)
model = ChatHuggingFace(llm=llm)

response = model.invoke("What is dark matter")
print(response.content)