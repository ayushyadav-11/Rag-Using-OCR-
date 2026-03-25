import os
from pathlib import Path
from typing import List
from langchain_docling import DoclingLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_upstage import ChatUpstage
from langchain_community.embeddings import JinaEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma
# from langchain_community.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores.utils import filter_complex_metadata
from pydantic import Field
from langchain_classic.chains import RetrievalQA
from docling.document_converter import DocumentConverter,PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions,TesseractOcrOptions



# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "data"                  # Folder with multiple files
CHROMA_PERSIST_DIR = "./chroma_db"
# os.environ["OPENAI_API_KEY"] = "YOUR_API_KEY_HERE"

# -----------------------------
# SUPPORTED FILE TYPES
# -----------------------------
SUPPORTED_TYPES = {
    ".pdf",
    ".xlsx",
    ".xls",
    ".docx",
    ".pptx",
}

pipeline_options = PdfPipelineOptions()

pipeline_options.do_ocr = True
pipeline_options.do_table_structure = True
pipeline_options.table_structure_options.do_cell_matching = True
pipeline_options.ocr_options.use_gpu = True
pipeline_options.ocr_options = TesseractOcrOptions()

doc_converter = DocumentConverter(
     format_options={
         InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
)

# -----------------------------
# 1. LOAD MULTIPLE FILES
# -----------------------------
# all_documents = []

# for file_path in Path(DATA_DIR).iterdir():
#     suffix = file_path.suffix.lower()

#     if suffix not in SUPPORTED_TYPES:
#         print(f"Skipping unsupported file: {file_path.name}")
#         continue

#     print(f"Loading: {file_path.name}")

#     loader = DoclingLoader(
#         file_path=str(file_path),
#         document_type=SUPPORTED_TYPES[suffix],
#     )

#     docs = loader.load()

#     # Add filename to metadata (important for traceability)
#     for d in docs:
#         d.metadata["source_file"] = file_path.name

#     all_documents.extend(docs)

# print(f"\nLoaded {len(all_documents)} document blocks total")

all_documents = []

for file_path in Path(DATA_DIR).iterdir():
    if file_path.suffix.lower() not in SUPPORTED_TYPES:
        print(f"Skipping unsupported file: {file_path.name}")
        continue

    print(f"Loading: {file_path.name}")

    loader = DoclingLoader(
        file_path=str(file_path)
    )

    docs = loader.load()

    for doc in docs:
        doc.metadata["source_file"] = file_path.name

    all_documents.extend(docs)

# conv_result = doc_converter.convert(Path(DATA_DIR))

# output_dir = Path("scratch")
# output_dir.mkdir(parents=True, exist_ok=True)
# doc_filename = conv_result.input.file.stem

# with (output_dir / f"{doc_filename}.txt").open("w", encoding="utf-8") as fp:
#     fp.write(conv_result.document.export_to_markdown(strict_text=True))


# -----------------------------
# 2. SPLIT DOCUMENTS
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)

split_docs = splitter.split_documents(all_documents)
print(f"Split into {len(split_docs)} chunks")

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
            doc_id = (
                doc.metadata.get("source_file", "") +
                doc.page_content[:50]
            )
            if doc_id not in seen:
                seen.add(doc_id)
                merged.append(doc)

        return merged[: self.k]

split_docs = filter_complex_metadata(split_docs)

# -----------------------------
# 3. VECTOR STORE (CHROMA)
# -----------------------------
embeddings = JinaEmbeddings(jina_api_key="jina_b91e606805ce4ee5aa6f5ab0e130ffe3HsVuaSqhq6Bkn6X8mMID_e6edAfa",model_name="jina-embeddings-v3")

vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory=CHROMA_PERSIST_DIR,
)

print("Chroma vector store ready")

# -----------------------------
# 4. BM25 RETRIEVER (KEYWORD)
# -----------------------------
bm25_retriever = BM25Retriever.from_documents(split_docs)
bm25_retriever.k = 5

# -----------------------------
# 5. VECTOR RETRIEVER
# -----------------------------
vector_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

# -----------------------------
# 6. HYBRID RETRIEVER (ENSEMBLE)
# -----------------------------

# hybrid_retriever = EnsembleRetriever(
#     retrievers=[bm25_retriever, vector_retriever],
#     weights=[0.4, 0.6],  # BM25 vs Vector importance
# )

hybrid_retriever = SimpleHybridRetriever(
    bm25_retriever=bm25_retriever,
    vector_retriever=vector_retriever,
    k=5,
)

# -----------------------------
# 7. QA CHAIN
# -----------------------------
llm = ChatUpstage(
    api_key="up_Pad5eTgtDJ5wY2j44rcNweQLDcyO5",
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
        print(
            f"- {doc.metadata.get('source_file')} | "
            f"page: {doc.metadata.get('page', 'N/A')}"
        )
