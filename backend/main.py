from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List
import os
from io import BytesIO

# LangChain imports for document processing and RAG
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Global Variables for RAG components ---
global_rag_chain = None
global_vectorstore = None
global_embeddings_model = None
global_llm = None
global_text_splitter = None
global_rag_prompt = None

# --- Pydantic Models for API Request/Response ---
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str

# --- FastAPI App ---
app = FastAPI(
    title="LegisLens AI Backend",
    description="API for querying regulatory documents using RAG.",
    version="1.0.0",
)

# --- Lifespan Events for App Startup ---
@app.on_event("startup")
async def startup_event():
    print("FastAPI startup: Initializing RAG components...")
    global global_rag_chain, global_vectorstore, global_embeddings_model, global_llm, global_text_splitter, global_rag_prompt

    try:
        global_embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        print("Embeddings model initialized for backend.")
    except Exception as e:
        print(f"Error initializing embeddings model during startup: {e}")
        exit(1)

    try:
        global_llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.2,
            max_output_tokens=1000
        )
        print(f"Gemini LLM '{global_llm.model}' initialized for backend.")
    except Exception as e:
        print(f"Error initializing Gemini LLM during startup: {e}")
        exit(1)

    global_text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    print("Text splitter initialized for backend.")

    global_vectorstore = Chroma(
        embedding_function=global_embeddings_model
    )
    print("Empty ChromaDB vector store initialized for backend.")

    global_rag_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are LegisLens AI, an intelligent assistant designed to help users understand regulatory documents. "
                   "Your goal is to answer the user's question ONLY based on the provided 'Context' sections. "
                   "Do not make up information. If the answer is not present in the provided context, "
                   "please state 'I do not have enough information in the provided context to answer that question.' "
                   "Keep your answers concise, accurate, and directly relevant to the question."),
        ("human", "Context: {context}\n\nQuestion: {input}")
    ])
    print("Prompt template defined for LegisLens AI.")

    global_rag_chain = (
        {"context": global_vectorstore.as_retriever(), "input": RunnablePassthrough()}
        | global_rag_prompt
        | global_llm
        | StrOutputParser()
    )
    print("RAG chain initialized for backend.")
    print("FastAPI startup: All RAG components initialized.")

@app.get("/")
async def read_root():
    return {"message": "Welcome to LegisLens AI Backend! Go to /docs for API documentation."}

@app.post("/upload_document")
async def upload_document_endpoint(file: UploadFile = File(...)):
    global global_vectorstore, global_embeddings_model, global_text_splitter, global_llm, global_rag_chain, global_rag_prompt

    if global_embeddings_model is None or global_text_splitter is None or global_llm is None or global_rag_prompt is None:
        raise HTTPException(status_code=500, detail="RAG components not initialized. Please ensure backend started correctly.")

    try:
        content = await file.read()
        file_extension = os.path.splitext(file.filename)[1].lower()
        temp_file_path = f"/tmp/{file.filename}"

        with open(temp_file_path, "wb") as f:
            f.write(content)

        if file_extension == ".pdf":
            loader = PyPDFLoader(temp_file_path)
        elif file_extension == ".txt":
            loader = TextLoader(temp_file_path)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload PDF or TXT.")

        raw_documents = loader.load()
        chunks_to_add = global_text_splitter.split_documents(raw_documents)

        if not chunks_to_add:
            raise HTTPException(status_code=400, detail="No text extracted or chunks created from document.")

        global_vectorstore = Chroma.from_documents(
            documents=chunks_to_add,
            embedding=global_embeddings_model
        )
        print(f"Backend: ChromaDB updated with {len(chunks_to_add)} new chunks from '{file.filename}'.")

        global_rag_chain = (
            {"context": global_vectorstore.as_retriever(), "input": RunnablePassthrough()}
            | global_rag_prompt
            | global_llm
            | StrOutputParser()
        )
        print("Backend: RAG chain rebuilt with updated vectorstore.")

        return {"filename": file.filename, "message": f"Document '{file.filename}' processed and knowledge base updated."}

    except Exception as e:
        print(f"Error processing uploaded document: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    if global_rag_chain is None:
        raise HTTPException(status_code=500, detail="RAG chain not initialized. Please ensure backend started correctly.")

    if global_vectorstore is None or global_vectorstore._collection.count() == 0:
         return QueryResponse(answer="No document has been uploaded yet. Please upload a regulatory document first.")

    try:
        response = global_rag_chain.invoke(request.query)
        return QueryResponse(answer=response)
    except Exception as e:
        print(f"Error during query processing: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")
