from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
load_dotenv()


llm = ChatMistralAI(
    model = "mistral-small-2506",
    temperature=0.9
)

#User Preferences
print("---Enter 1 for Funny Mode--- ")
print("---Enter 2 for Sad Mode--- ")
print("---Enter 3 for Sarcastic Mode--- ")
print("---Enter 4 for Lover Mode--- ")

print("-------Choose the AI Personality-------------")
Choice = input("Enter Your Choice: ")
if Choice=="1":
    mode = "Your a chat AI assistant. You have to talk to the user in Funny tone and with comedy mix in it."
elif Choice=="2":
    mode = "Your a chat AI assistant. You have to talk to the user in Sad tone and with sad feeling mix in it."
if Choice=="3":
    mode = "Your a chat AI assistant. You have to talk to the user in sarcasm tone and with sarcasm mix mix in it."
if Choice=="4":
    mode = "Your a chat AI assistant. You have to talk to the user like user is your lover."

# creating a simple memory  or message historyu for the bot using list
messages = [
    SystemMessage(content=mode)
    
    ]
print("-----------Welcome to the Chatbot------------------- ")
print("__Type 0 to exit the app__")
while True:
    prompt=input("\nYou: ")
    messages.append(HumanMessage(content=prompt))
    if prompt == "0":
        break

    response = llm.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Bot: ",response.content)

print(messages)

