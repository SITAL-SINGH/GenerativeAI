import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuration & Theming
st.set_page_config(page_title="Info Extractor", page_icon="📝", layout="centered")

# Custom CSS for a professional, minimalist aesthetic
st.markdown("""
    <style>
    /* Global Background and Typography */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0F1117;
        color: #FAFAFA;
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit headers and footers */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}

    /* Centering and spacing the main container */
    .block-container {
        padding-top: 5rem !important;
        max-width: 800px !important;
    }

    /* Styling the Text Area */
    .stTextArea textarea {
        background-color: #1A1C23 !important;
        color: #E2E8F0 !important;
        border: 1px solid #2D3748 !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
        font-size: 1rem !important;
        transition: border-color 0.3s ease;
    }
    
    .stTextArea textarea:focus {
        border-color: #4A5568 !important;
    }

    /* Button Styling */
    .stButton>button {
        width: 100%;
        background-color: #FFFFFF !important;
        color: #0F1117 !important;
        border-radius: 10px !important;
        border: none !important;
        font-weight: 600 !important;
        padding: 0.6rem 0 !important;
        margin-top: 1rem;
        transition: opacity 0.2s;
    }
    
    .stButton>button:hover {
        opacity: 0.9 !important;
    }

    /* Response Container */
    .response-box {
        background-color: #1A1C23;
        padding: 2rem;
        border-radius: 12px;
        border-left: 4px solid #4FD1C5;
        margin-top: 2.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Logic Initialization
load_dotenv()

@st.cache_resource
def init_model():
    return ChatMistralAI(
        model_name="mistral-small-2506",
        temperature=0.8
    )

model = init_model()

# 3. UI Content
st.markdown("<h1 style='text-align: center; font-weight: 600;'>Information Extraction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #718096; margin-bottom: 2rem;'>Enter a paragraph below to extract core entities and facts.</p>", unsafe_allow_html=True)

# User Input
user_para = st.text_area("Input Paragraph", height=250, placeholder="Paste the text you want to analyze here...", label_visibility="collapsed")

if st.button("Extract Insights"):
    if user_para.strip():
        with st.spinner("Processing text..."):
            # The original LangChain logic exactly as provided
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
                                                                                
                Extract information from this below paragraph                                 
                ### Paragraph:
                {paragraph}
                '''),
                ("human",
                '''
                Extract information from this below paragraph                                 
                ### Paragraph:
                {paragraph}
                ''')
            ])

            # invoking the user provided paragraph in the prompt
            final_prompt = prompt.invoke({"paragraph": user_para})
            response = model.invoke(final_prompt)
            
            # 4. Displaying Output
            st.markdown("<div class='response-box'>", unsafe_allow_html=True)
            st.markdown("### 🔍 Extraction Result")
            st.markdown(response.content)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("Please provide a paragraph first.")