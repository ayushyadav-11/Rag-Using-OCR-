import os
from pathlib import Path
from typing import List

from langchain_docling import DoclingLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_upstage import ChatUpstage
from langchain_community.embeddings import JinaEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores.utils import filter_complex_metadata
from pydantic import Field
from langchain_classic.chains import RetrievalQA

# Docling OCR
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, PaddleOcrOptions
from docling.datamodel.base_models import InputFormat

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = Path("data")
CHROMA_PERSIST_DIR = "./chroma_db"
OCR_OUTPUT_DIR = Path("ocr_text")
OCR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# OCR PIPELINE (PaddleOCR)
# -----------------------------
pdf_pipeline_options = PdfPipelineOptions(
    do_ocr=True,
    ocr_options=PaddleOcrOptions()  # Works on Windows
)

doc_converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_pipeline_options)
    }
)

# -----------------------------
# SUPPORTED FILE TYPES
# -----------------------------
SUPPORTED_TYPES = {".pdf", ".xlsx", ".xls", ".docx", ".pptx"}

# -----------------------------
# 1. LOAD FILES
# -----------------------------
all_documents = []

for file_path in DATA_DIR.iterdir():
    if file_path.suffix.lower() not in SUPPORTED_TYPES:
        print(f"Skipping unsupported file: {file_path.name}")
        continue

    print(f"Loading: {file_path.name}")

    # For PDFs, first do OCR and export text
    if file_path.suffix.lower() == ".pdf":
        result = doc_converter.convert(file_path)

        # Export OCR text
        txt_file = OCR_OUTPUT_DIR / f"{file_path.stem}.txt"
        with txt_file.open("w", encoding="utf-8") as f:
            for block in result.document.texts:
                f.write(block.text)
                f.write("\n\n")

        print(f"OCR exported: {txt_file}")

    # Load document with DoclingLoader
    loader = DoclingLoader(file_path=str(file_path))
    docs = loader.load()

    # Add filename to metadata
    for doc in docs:
        doc.metadata["source_file"] = file_path.name

    all_documents.extend(docs)

print(f"Loaded {len(all_documents)} document blocks total")

# -----------------------------
# 2. SPLIT DOCUMENTS
# -----------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
split_docs = splitter.split_documents(all_documents)
split_docs = filter_complex_metadata(split_docs)

print(f"Split into {len(split_docs)} chunks")

# -----------------------------
# 3. VECTOR STORE (CHROMA)
# -----------------------------
embeddings = JinaEmbeddings(
    jina_api_key="jina_b91e606805ce4ee5aa6f5ab0e130ffe3HsVuaSqhq6Bkn6X8mMID_e6edAfa",
    model_name="jina-embeddings-v3"
)

vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory=CHROMA_PERSIST_DIR,
)

print("Chroma vector store ready")

# -----------------------------
# 4. BM25 RETRIEVER
# -----------------------------
bm25_retriever = BM25Retriever.from_documents(split_docs)
bm25_retriever.k = 5

# -----------------------------
# 5. VECTOR RETRIEVER
# -----------------------------
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# -----------------------------
# 6. HYBRID RETRIEVER
# -----------------------------
class SimpleHybridRetriever(BaseRetriever):
    bm25_retriever: BaseRetriever = Field(...)
    vector_retriever: BaseRetriever = Field(...)
    k: int = 5

    def _get_relevant_documents(self, query: str) -> List[Document]:
        bm25_docs = self.bm25_retriever.invoke(query)
        vector_docs = self.vector_retriever.invoke(query)

        # Deduplicate while preserving order
        seen = set()
        merged = []

        for doc in bm25_docs + vector_docs:
            doc_id = doc.metadata.get("source_file", "") + doc.page_content[:50]
            if doc_id not in seen:
                seen.add(doc_id)
                merged.append(doc)

        return merged[: self.k]

hybrid_retriever = SimpleHybridRetriever(
    bm25_retriever=bm25_retriever,
    vector_retriever=vector_retriever,
    k=5
)

# -----------------------------
# 7. QA CHAIN
# -----------------------------
llm = ChatUpstage(
    api_key="YOUR_UPSTAGE_API_KEY",
    model="solar-pro2",
    reasoning_effort="high"
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=hybrid_retriever,
    chain_type="stuff",
    return_source_documents=True,
)

# -----------------------------
# 8. QUERY LOOP
# -----------------------------
while True:
    query = input("\nAsk a question (or 'exit'): ")
    if query.lower() == "exit":
        break

    result = qa_chain.invoke({"query": query})

    print("\nAnswer:")
    print(result["result"])

    print("\nSources:")
    for doc in result["source_documents"]:
        print(f"- {doc.metadata.get('source_file')} | page: {doc.metadata.get('page', 'N/A')}")
