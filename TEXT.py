import os

# 🔑 Add your NEW OpenAI API key here
os.environ["OPENAI_API_KEY"] = "sk"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load PDF
loader = PyPDFLoader("sathwick_4.pdf")
docs = loader.load()

# Split text
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(docs)

# Create embeddings + DB
embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(texts, embeddings)

llm = ChatOpenAI()

@app.get("/")
def home():
    return {"message": "Resume AI running 🔥"}

@app.post("/ask-resume")
def ask_resume(data: dict):
    try:
        question = data.get("question", "")

        if not question:
            return {"error": "No question provided"}

        docs = db.similarity_search(question)

        response = llm.invoke([
            {"role": "system", "content": "Answer clearly based on resume"},
            {"role": "user", "content": docs[0].page_content + "\n\n" + question}
        ])

        return {"answer": response.content}

    except Exception as e:
        return {"error": str(e)}