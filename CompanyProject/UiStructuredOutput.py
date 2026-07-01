import streamlit as st
import json
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

# 1. Page Setup
st.set_page_config(page_title="Intelligence Extractor", page_icon="🧬", layout="wide")

# 2. Professional & Minimalist CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #080808;
        color: #E0E0E0;
        font-family: 'Inter', sans-serif;
    }

    /* Hide Streamlit Branding */
    header, footer, #MainMenu {visibility: hidden;}

    /* Centered workspace */
    .block-container {
        max-width: 1000px;
        padding-top: 4rem;
        margin: auto;
    }

    /* Modern Text Area */
    .stTextArea textarea {
        background-color: #121212 !important;
        border: 1px solid #262626 !important;
        border-radius: 12px !important;
        color: #FFFFFF !important;
        padding: 20px !important;
    }

    /* Action Button */
    .stButton>button {
        width: 100%;
        background-color: #F5F5F5 !important;
        color: #000000 !important;
        border-radius: 8px !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 0.6rem 0 !important;
        transition: 0.3s ease;
    }
    
    .stButton>button:hover {
        background-color: #FFFFFF !important;
        transform: translateY(-1px);
    }

    /* Data Cards */
    .data-card {
        background-color: #121212;
        border: 1px solid #262626;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
    }

    .label {
        color: #666666;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# 3. Backend Logic Integration
load_dotenv()

class Schema(BaseModel):
    title: str
    summary: str
    key_entities: List[str]
    key_facts: List[str]
    imp_dates: Optional[dict]
    relations: List[str]

@st.cache_resource
def get_model():
    return ChatMistralAI(model_name="mistral-small-2506", temperature=0.1)

model = get_model()
parser = PydanticOutputParser(pydantic_object=Schema)

# 4. Header Section
st.markdown("<h1 style='font-weight: 600; letter-spacing: -1.5px;'>Intelligence Extractor</h1>", unsafe_allow_html=True)
st.markdown("<p style='color: #666;'>Paste raw text to generate structured entity and relational mapping.</p>", unsafe_allow_html=True)
st.write("---")

# 5. Input Area
user_para = st.text_area("Input Paragraph", height=200, placeholder="Enter the text to be parsed...", label_visibility="collapsed")

if st.button("PROCESS ANALYTICS"):
    if user_para.strip():
        with st.spinner("Decoding structure..."):
            try:
                # Prompt setup
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "Extract the key and essential information from the paragraph.\n{format_instructions}"),
                    ("human", "{paragraph}")
                ])

                # Execution
                final_prompt = prompt.invoke({
                    "paragraph": user_para,
                    "format_instructions": parser.get_format_instructions()
                })

                response = model.invoke(final_prompt)
                data = parser.parse(response.content)

                # 6. Structured UI Display
                st.write("")
                
                # Title & Summary Card
                st.markdown(f"""
                <div class="data-card">
                    <div class="label">Main Topic</div>
                    <h2 style="margin: 0; font-weight: 500;">{data.title}</h2>
                    <br>
                    <div class="label">Executive Summary</div>
                    <p style="color: #BBB; line-height: 1.6;">{data.summary}</p>
                </div>
                """, unsafe_allow_html=True)

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("<div class='data-card'><div class='label'>Key Entities</div>", unsafe_allow_html=True)
                    for item in data.key_entities:
                        st.markdown(f"• {item}")
                    st.markdown("</div>", unsafe_allow_html=True)

                    st.markdown("<div class='data-card'><div class='label'>Relationships</div>", unsafe_allow_html=True)
                    for item in data.relations:
                        st.markdown(f"• {item}")
                    st.markdown("</div>", unsafe_allow_html=True)

                with col2:
                    st.markdown("<div class='data-card'><div class='label'>Key Facts</div>", unsafe_allow_html=True)
                    for item in data.key_facts:
                        st.markdown(f"• {item}")
                    st.markdown("</div>", unsafe_allow_html=True)

                    if data.imp_dates:
                        st.markdown("<div class='data-card'><div class='label'>Important Dates</div>", unsafe_allow_html=True)
                        st.json(data.imp_dates)
                        st.markdown("</div>", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Failed to parse structured data. The LLM response might be malformed. Error: {e}")
    else:
        st.warning("Please provide a paragraph for analysis.")