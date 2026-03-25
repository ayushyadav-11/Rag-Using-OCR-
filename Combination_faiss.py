# import os
# from pathlib import Path
# from typing import List

# from langchain_docling import DoclingLoader
# from langchain_core.documents import Document
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_upstage import ChatUpstage
# from langchain_community.embeddings import JinaEmbeddings
# from langchain_core.retrievers import BaseRetriever
# from langchain_community.retrievers import BM25Retriever
# from pydantic import Field
# from langchain_classic.chains import RetrievalQA
# from tqdm import tqdm
# # FAISS
# from langchain_community.vectorstores import FAISS

# # Docling OCR
# from docling.document_converter import DocumentConverter, PdfFormatOption
# from docling.datamodel.pipeline_options import PdfPipelineOptions
# from docling.datamodel.base_models import InputFormat

# # -----------------------------
# # CONFIG
# # -----------------------------
# DATA_DIR = Path("data")
# FAISS_PERSIST_DIR = Path("./faiss_index")
# OCR_OUTPUT_DIR = Path("ocr_text")
# OCR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # -----------------------------
# # OCR PIPELINE (PaddleOCR)
# # -----------------------------
# pipeline_options = PdfPipelineOptions()
# pipeline_options.do_ocr = True
# pipeline_options.do_table_structure = True
# pipeline_options.table_structure_options.do_cell_matching = True

# doc_converter = DocumentConverter(
#     format_options={
#         InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
#     }
# )

# # -----------------------------
# # SUPPORTED FILE TYPES
# # -----------------------------
# SUPPORTED_TYPES = {".pdf", ".xlsx", ".xls", ".docx", ".pptx"}

# # -----------------------------
# # 1. LOAD FILES
# # -----------------------------
# all_documents = []

# for file_path in DATA_DIR.iterdir():
#     if file_path.suffix.lower() not in SUPPORTED_TYPES:
#         print(f"Skipping unsupported file: {file_path.name}")
#         continue

#     print(f"Loading: {file_path.name}")

#     # For PDFs, perform OCR and export text
#     if file_path.suffix.lower() == ".pdf":
#         result = doc_converter.convert(file_path)

#         txt_file = OCR_OUTPUT_DIR / f"{file_path.stem}.txt"
#         with txt_file.open("w", encoding="utf-8") as f:
#             for block in result.document.texts:
#                 f.write(block.text)
#                 f.write("\n\n")
#         print(f"OCR exported: {txt_file}")

#     # Load document using DoclingLoader
#     loader = DoclingLoader(file_path=str(file_path))
#     docs = loader.load()

#     for doc in docs:
#         doc.metadata["source_file"] = file_path.name

#     all_documents.extend(docs)

# print(f"Loaded {len(all_documents)} document blocks total")

# # -----------------------------
# # 2. SPLIT DOCUMENTS
# # -----------------------------
# splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
# split_docs = splitter.split_documents(all_documents)
# print(f"Split into {len(split_docs)} chunks")

# # -----------------------------
# # 3. VECTOR STORE (FAISS)
# # -----------------------------
# embeddings = JinaEmbeddings(
#     jina_api_key="jina_b91e606805ce4ee5aa6f5ab0e130ffe3HsVuaSqhq6Bkn6X8mMID_e6edAfa",
#     model_name="jina-embeddings-v3"
# )

# # vectorstore = FAISS.from_documents(
# #     documents=split_docs,
# #     embedding=embeddings
# # )

# vectorstore = None
# BATCH_SIZE = 200  # MUST be <= 512

# for i in tqdm(range(0, len(split_docs), BATCH_SIZE)):
#     batch_docs = split_docs[i:i + BATCH_SIZE]

#     if vectorstore is None:
#         vectorstore = FAISS.from_documents(
#             documents=batch_docs,
#             embedding=embeddings
#         )
#     else:
#         vectorstore.add_documents(batch_docs)

# print("✅ FAISS vector store created successfully")

# # Optionally save FAISS index
# FAISS_PERSIST_DIR.mkdir(exist_ok=True)
# vectorstore.save_local(str(FAISS_PERSIST_DIR))
# print("FAISS vector store ready")

# # -----------------------------
# # 4. BM25 RETRIEVER
# # -----------------------------
# bm25_retriever = BM25Retriever.from_documents(split_docs)
# bm25_retriever.k = 5

# # -----------------------------
# # 5. VECTOR RETRIEVER
# # -----------------------------
# vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# # -----------------------------
# # 6. HYBRID RETRIEVER
# # -----------------------------
# class SimpleHybridRetriever(BaseRetriever):
#     bm25_retriever: BaseRetriever = Field(...)
#     vector_retriever: BaseRetriever = Field(...)
#     k: int = 5

#     def _get_relevant_documents(self, query: str) -> List[Document]:
#         bm25_docs = self.bm25_retriever.invoke(query)
#         vector_docs = self.vector_retriever.invoke(query)

#         seen = set()
#         merged = []

#         for doc in bm25_docs + vector_docs:
#             doc_id = doc.metadata.get("source_file", "") + doc.page_content[:50]
#             if doc_id not in seen:
#                 seen.add(doc_id)
#                 merged.append(doc)

#         return merged[:self.k]

# hybrid_retriever = SimpleHybridRetriever(
#     bm25_retriever=bm25_retriever,
#     vector_retriever=vector_retriever,
#     k=5
# )

# # -----------------------------
# # 7. QA CHAIN
# # -----------------------------
# llm = ChatUpstage(
#     api_key="up_Pad5eTgtDJ5wY2j44rcNweQLDcyO5",
#     model="solar-pro2",
#     reasoning_effort="high"
# )

# qa_chain = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=hybrid_retriever,
#     chain_type="stuff",
#     return_source_documents=True,
# )

# # -----------------------------
# # 8. QUERY LOOP
# # -----------------------------
# while True:
#     query = input("\nAsk a question (or 'exit'): ")
#     if query.lower() == "exit":
#         break

#     result = qa_chain.invoke({"query": query})

#     print("\nAnswer:")
#     print(result["result"])

#     print("\nSources:")
#     for doc in result["source_documents"]:
#         print(f"- {doc.metadata.get('source_file')} | page: {doc.metadata.get('page', 'N/A')}")



import json
import hashlib
from pathlib import Path
from typing import List

from langchain_docling import DoclingLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import JinaEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_classic.chains import RetrievalQA
from langchain_upstage import ChatUpstage
from langchain_community.vectorstores import FAISS
from pydantic import Field

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = Path("data")
FAISS_DIR = Path("faiss_index")
FAISS_DIR.mkdir(exist_ok=True)
EMBEDDED_IDS_FILE = FAISS_DIR / "embedded_ids.json"

JINA_API_KEY = "jina_b91e606805ce4ee5aa6f5ab0e130ffe3HsVuaSqhq6Bkn6X8mMID_e6edAfa"
UPSTAGE_API_KEY = "up_Pad5eTgtDJ5wY2j44rcNweQLDcyO5"

BATCH_SIZE = 200  # MUST be <= 512 for Jina

# -----------------------------
# UTILITIES
# -----------------------------
def chunk_id(doc: Document) -> str:
    """Stable ID per chunk"""
    base = doc.metadata.get("source_file", "") + doc.page_content
    return hashlib.sha256(base.encode("utf-8")).hexdigest()

def load_embedded_ids() -> set:
    if EMBEDDED_IDS_FILE.exists():
        return set(json.loads(EMBEDDED_IDS_FILE.read_text()))
    return set()

def save_embedded_ids(ids: set):
    EMBEDDED_IDS_FILE.write_text(json.dumps(list(ids), indent=2))

# -----------------------------
# 1. LOAD DOCUMENTS
# -----------------------------
all_docs = []

for file_path in DATA_DIR.iterdir():
    if not file_path.is_file():
        continue

    print(f"Loading: {file_path.name}")
    loader = DoclingLoader(file_path=str(file_path))
    docs = loader.load()

    for d in docs:
        d.metadata["source_file"] = file_path.name

    all_docs.extend(docs)

print(f"Loaded {len(all_docs)} documents")

# -----------------------------
# 2. SPLIT DOCUMENTS (SAFE SIZE)
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)

split_docs = splitter.split_documents(all_docs)

print(f"Split into {len(split_docs)} chunks")

# -----------------------------
# 3. LOAD OR CREATE FAISS
# -----------------------------
embeddings = JinaEmbeddings(
    jina_api_key=JINA_API_KEY,
    model_name="jina-embeddings-v3"
)

embedded_ids = load_embedded_ids()

if (FAISS_DIR / "index.faiss").exists():
    print("🔁 Loading existing FAISS index")
    vectorstore = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )
else:
    vectorstore = None

# -----------------------------
# 4. FILTER NEW DOCUMENTS
# -----------------------------
new_docs = []
for doc in split_docs:
    cid = chunk_id(doc)
    if cid not in embedded_ids:
        new_docs.append(doc)

print(f"New chunks to embed: {len(new_docs)}")

# -----------------------------
# 5. EMBED IN BATCHES
# -----------------------------
for i in range(0, len(new_docs), BATCH_SIZE):
    batch = new_docs[i:i + BATCH_SIZE]

    if vectorstore is None:
        vectorstore = FAISS.from_documents(batch, embeddings)
    else:
        vectorstore.add_documents(batch)

    for d in batch:
        embedded_ids.add(chunk_id(d))

# -----------------------------
# 6. SAVE STATE
# -----------------------------
if vectorstore:
    vectorstore.save_local(str(FAISS_DIR))
    save_embedded_ids(embedded_ids)

print("✅ FAISS ready with persistence")

# -----------------------------
# 7. HYBRID RETRIEVER
# -----------------------------
bm25 = BM25Retriever.from_documents(split_docs)
bm25.k = 5

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

class SimpleHybridRetriever(BaseRetriever):
    bm25: BaseRetriever = Field(...)
    vector: BaseRetriever = Field(...)
    k: int = 5

    def _get_relevant_documents(self, query: str) -> List[Document]:
        docs = self.bm25.invoke(query) + self.vector.invoke(query)
        seen, merged = set(), []

        for d in docs:
            cid = chunk_id(d)
            if cid not in seen:
                seen.add(cid)
                merged.append(d)

        return merged[:self.k]

retriever = SimpleHybridRetriever(
    bm25=bm25,
    vector=vector_retriever
)

# -----------------------------
# 8. QA CHAIN
# -----------------------------
llm = ChatUpstage(
    api_key=UPSTAGE_API_KEY,
    model="solar-pro2",
    reasoning_effort='high'
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# -----------------------------
# 9. QUERY LOOP
# -----------------------------
while True:
    q = input("\nAsk (or exit): ")
    if q.lower() == "exit":
        break

    res = qa.invoke({"query": q})

    print("\nAnswer:\n", res["result"])
    print("\nSources:")
    for d in res["source_documents"]:
        print("-", d.metadata.get("source_file"))
  