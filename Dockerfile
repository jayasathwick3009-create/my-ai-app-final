FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install fastapi uvicorn langchain langchain-community langchain-openai faiss-cpu pypdf
CMD ["python", "-m", "uvicorn", "TEXT:app", "--host", "0.0.0.0", "--port", "8000"]