from langchain_docling import DoclingLoader


from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA

import os

# -----------------------------
# CONFIG
# -----------------------------
EXCEL_FILE_PATH = "data/example.xlsx"
CHROMA_PERSIST_DIR = "./chroma_db"

os.environ["OPENAI_API_KEY"] = "YOUR_API_KEY_HERE"

# -----------------------------
# 1. LOAD EXCEL USING DOCLING
# -----------------------------
loader = DoclingLoader(
    file_path=EXCEL_FILE_PATH,
)

documents = loader.load()

print(f"Loaded {len(documents)} document blocks from Excel")

# -----------------------------
# 2. SPLIT DOCUMENTS
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)

split_docs = text_splitter.split_documents(documents)

print(f"Split into {len(split_docs)} chunks")

# -----------------------------
# 3. CREATE / LOAD CHROMA VECTOR DB
# -----------------------------
embedding = OpenAIEmbeddings()

vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding,
    persist_directory=CHROMA_PERSIST_DIR,
)

vectorstore.persist()

print("Chroma vector DB created and persisted")

# -----------------------------
# 4. CREATE QA CHAIN
# -----------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    chain_type="stuff",
)

# -----------------------------
# 5. ASK QUESTIONS
# -----------------------------
while True:
    query = input("\nAsk a question about the Excel file (or type 'exit'): ")
    if query.lower() == "exit":
        break

    answer = qa_chain.run(query)
    print("\nAnswer:", answer)
