from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()


model = ChatMistralAI(
    model_name="mistral-small-2506",
    temperature=0.8
)


# creating the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system",
    '''
    You are an expert information extraction assistant.

    Your task is to read the given paragraph and extract the most important and useful information.

    ### Instructions:
    - Focus only on relevant and meaningful information
    - Do not include unnecessary details or repetition
    - Do not add or assume information not present in the text
    - Keep the output clear, concise, and well-structured

    ### Output:
    Provide the result in a clean and short summary, readable format with the following sections:

    Main Topic:
    Summary: 
    Key Entities:
    Key Facts:
    Important Numbers / Dates:
    Relationships:
                                          

'''),
    ("human",
    '''
    Extract information from this below paragraph                                 
    ### Paragraph:
    {paragraph}
''')
])

user_para = input("Enter your paragraph: ")

# invoking the user provided paragraph in the prompt
final_prompt = prompt.invoke(
    {"paragraph": user_para}
)

response = model.invoke(final_prompt)
print(response.content)