import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="Persona Chatbot",
    page_icon="✨",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# 2. Initialize the Model (Cached so it doesn't reload on every interaction)
@st.cache_resource
def get_model():
    return ChatMistralAI(
        model="mistral-small-2506",
        temperature=0.9
    )

llm = get_model()

# 3. Define Personas cleanly using a dictionary
personas = {
    "🤣 Funny": "You are a chat AI assistant. Talk to the user in a funny tone with comedy mixed in.",
    "😢 Sad": "You are a chat AI assistant. Talk to the user in a sad tone with sad feelings mixed in.",
    "😒 Sarcastic": "You are a chat AI assistant. Talk to the user in a sarcastic tone.",
    "❤️ Lover": "You are a chat AI assistant. Talk to the user like they are your lover."
}

# 4. UI: Sidebar for Settings
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("Choose your AI's personality:")
    # Radio buttons are a clean, minimalist way to select mutually exclusive options
    selected_persona = st.radio("Personality Mode", list(personas.keys()), label_visibility="collapsed")
    
    st.divider()
    
    # Add a clear chat button for better UX
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []

# 5. Session State Management
# Streamlit reruns the script top-to-bottom on every click. We use session_state to remember things.
# If the user changes the persona, we restart the chat with the new System Prompt.
if "current_persona" not in st.session_state or st.session_state.current_persona != selected_persona:
    st.session_state.current_persona = selected_persona
    st.session_state.messages = [
        SystemMessage(content=personas[selected_persona])
    ]

# 6. UI: Main Chat Interface
st.title("✨ Persona Chatbot")
st.markdown(f"*Currently chatting in **{selected_persona}** mode.*")
st.divider()

# Display chat history (skipping the hidden SystemMessage at index 0)
for msg in st.session_state.messages:
    if isinstance(msg, SystemMessage):
        continue
    
    # Assign roles for Streamlit's native chat UI elements
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# 7. User Input & AI Response
# The := operator assigns the input to 'prompt' and checks if it's not empty simultaneously
if prompt := st.chat_input("Type your message here..."):
    
    # Immediately show the user's message in the UI
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Generate and show the AI's response with a loading spinner
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(st.session_state.messages)
            st.markdown(response.content)
            
    # Save the AI's response to the history so it remembers next time
    st.session_state.messages.append(AIMessage(content=response.content))