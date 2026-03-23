import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from core.config import get_logger
from core.document_processor import process_pdf
from core.vector_store import get_vector_store
from core.qa_chain import build_qa_chain

logger = get_logger(__name__)

st.set_page_config(page_title="PDF Intelligent Q&A", page_icon="📄", layout="centered")
st.title("📄 PDF Intelligent Q&A (RAG)")

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Sidebar ---
with st.sidebar:
    st.header("1. Ingestion")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    
    if uploaded_file and st.button("Process"):
        with st.spinner("Building Knowledge Base..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    path = tmp.name
                
                chunks = process_pdf(path)
                vector_store = get_vector_store(chunks)
                st.session_state.qa_chain = build_qa_chain(vector_store)
                st.session_state.chat_history = []
                st.success("Indexing Ready!")
            except Exception as e:
                st.error(f"Error: {e}")
            finally:
                if 'path' in locals() and os.path.exists(path):
                    os.remove(path)

# --- Chat Interface ---
st.header("2. AI Inquiry")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_question := st.chat_input("Ask about the document..."):
    if not st.session_state.qa_chain:
        st.warning("Please upload a PDF first!")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            try:
                # Format memory
                raw = st.session_state.chat_history[:-1]
                history = [(raw[i]["content"], raw[i+1]["content"]) for i in range(0, len(raw), 2) if i+1 < len(raw)]

                # Streaming Generator
                def response_generator():
                    full_text = ""
                    # Use .stream() for typewriter effect
                    for chunk in st.session_state.qa_chain.stream({"question": user_question, "chat_history": history}):
                        if "answer" in chunk:
                            token = chunk["answer"]
                            full_text += token
                            yield token
                    st.session_state.last_full_answer = full_text

                # Display stream and save result
                complete_answer = st.write_stream(response_generator())
                st.session_state.chat_history.append({"role": "assistant", "content": complete_answer})
                
            except Exception as e:
                st.error("Generation failed.")
                logger.error(f"Stream Error: {e}")