import os

# 🔑 Add your OpenAI API key here
os.environ["OPENAI_API_KEY"] = ""YOUR_API_KEY""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# 📄 Load your resume PDF
loader = PyPDFLoader("sathwick_4.pdf")
docs = loader.load()

# ✂️ Split into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
texts = text_splitter.split_documents(docs)

# 🔢 Convert to embeddings
embeddings = OpenAIEmbeddings()

# 🗂️ Store in FAISS (vector DB)
db = FAISS.from_documents(texts, embeddings)

# ❓ Ask a question
query = "What skills does this person have?"

# 🔍 Search relevant chunks
docs = db.similarity_search(query)

# 🤖 Ask AI using retrieved content
llm = ChatOpenAI()

response = llm.invoke([
    {"role": "system", "content": "Answer only from the resume"},
    {"role": "user", "content": docs[0].page_content + "\n\n" + query}
])

# 🖨️ Print answer
print("\n🤖 Answer:\n")
print(response.content)