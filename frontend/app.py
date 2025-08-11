import streamlit as st
import requests
import os
from io import BytesIO

# --- Configuration ---
# This URL will be injected when the file is written from Colab
FASTAPI_URL = "YOUR_FASTAPI_NGROK_URL_HERE" # This placeholder is replaced in Colab script

# --- Page Configuration ---
st.set_page_config(
    page_title="LegisLens AI",
    page_icon="⚖️",
    layout="centered",
    initial_sidebar_state="auto"
)

# --- Header ---
st.title("⚖️ LegisLens AI: Regulatory Compliance Assistant")
st.markdown("""
    Understand complex legal and regulatory documents with ease.
    Upload your policy, then ask questions about its content.
""")

# --- Document Upload Section ---
st.header("1. Upload Document")
uploaded_file = st.file_uploader(
    "Choose a PDF or TXT file",
    type=["pdf", "txt"],
    help="Upload your regulatory document here. The AI will answer questions based on its content."
)

if uploaded_file is not None:
    file_details = {
        "FileName": uploaded_file.name,
        "FileType": uploaded_file.type,
        "FileSize": uploaded_file.size
    }
    st.write(file_details)

    try:
        with st.spinner("Uploading and processing document..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            response = requests.post(f"{FASTAPI_URL}/upload_document", files=files)
            if response.status_code == 200:
                st.success(f"Document '{uploaded_file.name}' processed and knowledge base updated.")
            else:
                st.error(f"Failed to upload document: {response.status_code} - {response.text}")
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the FastAPI backend. Is it running and is the URL correct?")
    except Exception as e:
        st.error(f"An unexpected error occurred during upload: {e}")

# --- Query Section ---
st.header("2. Ask a Question")
query_text = st.text_area(
    "Enter your question about the document:",
    placeholder="e.g., What are the data retention requirements for customer information?",
    height=100
)

if st.button("Get Answer", help="Click to get an answer from LegisLens AI based on the uploaded document."):
    if query_text:
        if not FASTAPI_URL or FASTAPI_URL == "YOUR_FASTAPI_NGROK_URL_HERE":
            st.error("Please update the `FASTAPI_URL` variable in `frontend/app.py` with your ngrok URL.")
        else:
            try:
                with st.spinner("LegisLens AI is thinking..."):
                    response = requests.post(
                        f"{FASTAPI_URL}/query",
                        json={"query": query_text}
                    )
                    if response.status_code == 200:
                        answer = response.json().get("answer", "No answer found.")
                        st.subheader("LegisLens AI's Answer:")
                        st.info(answer)
                    else:
                        st.error(f"Error from backend: {response.status_code} - {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to the FastAPI backend. Is it running and is the URL correct?")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")
    else:
        st.warning("Please enter a question.")

st.markdown("---")
st.caption("Powered by LangChain, FastAPI, Streamlit, ChromaDB, and Google Gemini 1.5")
