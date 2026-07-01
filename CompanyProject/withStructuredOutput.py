from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from dataclasses import dataclass
from langchain_core.output_parsers import PydanticOutputParser
load_dotenv()


model = ChatMistralAI(
    model_name="mistral-small-2506",
    temperature=0.8
)

# schema for our output
@dataclass
class Schema(BaseModel):
    title: str
    summary: str
    key_entities: List[str]
    key_facts: List[str]
    imp_dates: Optional[dict]
    relations: List[str]

# creating the parser
parser = PydanticOutputParser(
    pydantic_object=Schema
)

# creating the prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", 
         '''
        Extract the key and essential information from the paragraph.
            {format_instructions}

        '''),
        ("human",
         '''    
            {paragraph}
        '''
         )
    ]
)

user_para = input("Enter your paragraph: ")

# invoking the user provided paragraph in the prompt
final_prompt = prompt.invoke(
    {"paragraph": user_para,
     "format_instructions": parser.get_format_instructions()}
)

response = model.invoke(final_prompt)
data = parser.parse(response.content)
print(data)