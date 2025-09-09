import streamlit as st
from dotenv import load_dotenv
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from pathlib import Path
from classes.rag import RAG
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv("./.env")

DATA_DIR_PATH = Path("./data")
DATASTORE_DIR_PATH = Path("./datastore")

# Set page config
st.set_page_config(page_title="Chatbot", page_icon="💬", layout="centered")

st.title("💬 Chatbot")

history = StreamlitChatMessageHistory(key="chat_messages")

with st.spinner("Wait for it...", show_time=True):
    if "rag" not in st.session_state:
        st.session_state["rag"] = RAG(
            pdf_dir_path=DATA_DIR_PATH, 
            google_llm="gemini-2.5-flash-lite", 
            huggingface_embedding="sentence-transformers/all-mpnet-base-v2",
            datastore_dir_path=DATASTORE_DIR_PATH
        )

chat_history = []

# Display previous messages
for msg in history.messages:
    prefix = "YOU: " if isinstance(msg, HumanMessage) else "AI: "
    st.markdown(f"{prefix}")
    st.markdown(f"{msg.content}")
    chat_history.append(msg.content)

# Input box for user
if query := st.chat_input("Type your message..."):
    # Add user message
    history.add_message(HumanMessage(content=query))

    chat_history_text = "\n\n".join(chat_history)
    answer = st.session_state["rag"].answer(query=query, chat_history=chat_history_text)
    history.add_message(AIMessage(content=answer))

    # Rerun to display new messages
    st.rerun()
