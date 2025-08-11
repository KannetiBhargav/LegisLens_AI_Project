# ⚖️ LegisLens AI: Regulatory Compliance Assistant

## Project Overview

**LegisLens AI** is an intelligent, AI-powered assistant designed to simplify the understanding and compliance of complex legal and regulatory documents. Users can upload various policy documents (PDFs, text files), and then leverage natural language queries to extract specific information, understand obligations, and perform basic compliance spot-checks.

This project demonstrates a robust implementation of **Retrieval Augmented Generation (RAG)**, integrating cutting-edge LLMs with a custom knowledge base for grounded and accurate responses, minimizing hallucinations. It's built with a modular architecture suitable for real-world deployment.

## ✨ Features

-   **Document Ingestion:** Upload PDF and plain text regulatory documents.
-   **Intelligent Q&A:** Ask natural language questions about uploaded policies.
-   **Context-Aware Responses:** Answers are grounded in the provided document content using RAG.
-   **Compliance Spot-Check (Agentic Behavior):** Summarize key obligations or relevant sections based on user-described scenarios.
-   **User-Friendly Interface:** Intuitive web application built with Streamlit.
-   **Scalable Backend:** Robust API built with FastAPI for processing requests.
-   **Secure API Key Management:** Uses `.env` files and `.gitignore` to protect sensitive credentials.

## 🚀 Technologies Used

-   **LangChain:** Framework for building LLM-powered applications, orchestrating RAG pipelines and agents.
-   **Google Gemini 1.5 Flash:** Powerful Large Language Model (LLM) for generative tasks (accessed via API).
-   **Hugging Face Embeddings (`all-MiniLM-L6-v2`):** Efficient, open-source model for converting text to numerical vectors (embeddings).
-   **ChromaDB:** Lightweight, in-memory (for local deployment) or persistent (for full deployment) vector database for storing and retrieving document embeddings.
-   **FastAPI:** Modern, high-performance web framework for the backend API.
-   **Streamlit:** Open-source framework for quickly building interactive web applications (frontend).
-   **Python-dotenv:** For managing environment variables securely.
-   **PyPDF:** For extracting text from PDF documents.
-   **Pyngrok:** For creating public tunnels to access local (Colab) FastAPI server.
-   **Transformers, Accelerate, BitsAndBytes:** For efficient local execution of embedding models.

## 📦 Project Structure


LegisLens_AI_Project/
├── backend/
│   └── main.py              # FastAPI application defining API endpoints and RAG logic
├── frontend/
│   └── app.py               # Streamlit application for the user interface
├── data/
│   ├── compliance_policy.txt # Sample regulatory document (GDPR summary)
│   └── remote_work_policy.txt# Sample remote work policy
├── .env.example             # Example .env file for environment variables (DO NOT UPLOAD .env)
├── .gitignore               # Specifies files/directories to ignore in Git
├── README.md                # This project README file
└── requirements.txt         # Lists all Python dependencies


## ⚙️ Setup and Local Development (Google Colab)

To set up and run LegisLens AI in a Google Colab environment:

### Prerequisites

-   A Google Account
-   A [Google Gemini API Key](https://aistudio.google.com/app/apikey)
-   An [ngrok Authentication Token](https://dashboard.ngrok.com/get-started/your-authtoken) (free tier allows one simultaneous session)

### Steps

1.  **Create Project Directory Structure:**
    Run the following in a new Colab notebook (e.g., `project_structure.ipynb`):
    ```bash
    import os
    project_root = "LegisLens_AI_Project"
    os.makedirs(project_root, exist_ok=True)
    os.makedirs(os.path.join(project_root, "backend"), exist_ok=True)
    os.makedirs(os.path.join(project_root, "frontend"), exist_ok=True)
    os.makedirs(os.path.join(project_root, "data"), exist_ok=True)
    os.makedirs(os.path.join(project_root, "utils"), exist_ok=True)
    ```

2.  **`backend_app.ipynb` Setup (Backend - FastAPI & RAG Core):**
    -   Open a new Colab notebook and name it `backend_app.ipynb`.
    -   Run the following installations:
        ```bash
        !pip install langchain-google-genai langchain-community langchain-huggingface sentence-transformers chromadb fastapi uvicorn python-multipart streamlit pypdf python-dotenv transformers accelerate bitsandbytes google-generativeai pyngrok
        ```
    -   Create and load your `.env` file (replace placeholders):
        ```python
        %%writefile .env
        GOOGLE_API_KEY=YOUR_GEMINI_API_KEY_HERE
        NGROK_AUTH_TOKEN=YOUR_NGROK_AUTH_TOKEN_HERE
        ```
        ```python
        from dotenv import load_dotenv
        import os
        from pyngrok import ngrok
        load_dotenv()
        os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY") # Ensure it's in os.environ
        ngrok.set_auth_token(os.getenv("NGROK_AUTH_TOKEN"))
        print("API Keys and ngrok authenticated.")
        ```
    -   Write `backend/main.py`, `data/compliance_policy.txt`, `data/remote_work_policy.txt` into the `LegisLens_AI_Project` directory using `%%writefile` commands (as provided in Step 2 of Phase 3).
    -   Finally, run the FastAPI backend. **Keep this cell running!** Copy the `ngrok` URL it provides.
        ```python
        import uvicorn
        import nest_asyncio
        from pyngrok import ngrok
        nest_asyncio.apply()
        ngrok.kill()
        public_url = ngrok.connect(8000)
        print(f"FastAPI app will be available at: {public_url}")
        uvicorn.run("LegisLens_AI_Project.backend.main:app", host="0.0.0.0", port=8000, log_level="info", reload=True)
        ```

3.  **`frontend_app.ipynb` Setup (Frontend - Streamlit):**
    -   Open a second new Colab notebook and name it `frontend_app.ipynb`.
    -   Run the following installations:
        ```bash
        !pip install streamlit requests python-dotenv
        ```
    -   Load environment variables (optional):
        ```python
        from dotenv import load_dotenv
        load_dotenv()
        ```
    -   Write `frontend/app.py` into the `LegisLens_AI_Project` directory using `%%writefile`. **IMPORTANT: Edit `FASTAPI_URL` inside `app.py` content to the `ngrok` URL copied from `backend_app.ipynb`.**
        ```python
        # Copy the %%writefile command for frontend/app.py from Step 2 of Phase 3
        # REMEMBER TO UPDATE FASTAPI_URL!
        ```
    -   Finally, run your Streamlit frontend. **Keep this cell running!** Look for the public URL in the cell output or the Colab Ports tab.
        ```python
        import subprocess
        import time
        import os
        os.makedirs("LegisLens_AI_Project/frontend", exist_ok=True) # Ensure dir exists
        streamlit_port = 8501
        print(f"Starting Streamlit app on port {streamlit_port}.")
        process = subprocess.Popen([
            "streamlit", "run", "LegisLens_AI_Project/frontend/app.py",
            "--server.port", str(streamlit_port),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false"
        ])
        time.sleep(5)
        print("\n--- Streamlit App Launch Information ---")
        print("1. Look directly above this cell's output for a message like 'External URL: https://<hash>[-8501.colab.googleusercontent.com/](https://-8501.colab.googleusercontent.com/)'")
        print("2. Alternatively, click on the 'Ports' tab in the left sidebar of Colab (icon looks like a network plug or stacked squares).")
        print("3. Find port 8501 and click on the associated public URL to open your LegisLens AI app.")
        print("IMPORTANT: Ensure your FastAPI backend (from backend_app.ipynb) is still running in its separate Colab tab.")
        ```

4.  **Access LegisLens AI:**
    -   Open the Streamlit URL you found in your browser.
    -   Upload a document (e.g., `data/compliance_policy.txt` or `data/remote_work_policy.txt`).
    -   Ask questions!

