from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

#initializing the model
# model = init_chat_model("google_genai:gemini-2.5-flash-lite")

# response = model.invoke("What can you say about the future of humanity")
# print(response.content)


# Initialize the model and explicitly disable Vertex AI
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash",
#     temperature=0.7,
#     vertexai=False  # <-- This guarantees it will only use your simple API key
# )

# Test the connection
# response = llm.invoke("Hello! Are you successfully connected?")
# print(response.content)


#Grok 
# model = init_chat_model("groq:meta-llama/llama-4-scout-17b-16e-instruct")

# response = model.invoke("What do you mean by sarcasm")
# print(response.content)

# Mistral
# model = init_chat_model("mistral-small-2506")

# response = model.invoke("What do you mean by sarcasm")
# print(response.content)

# using temperature hyperparameter
model = init_chat_model("mistral-small-2506", temperature=1, max_tokens = 20)

response = model.invoke("Write short fantasy novel.")
print(response.content)

