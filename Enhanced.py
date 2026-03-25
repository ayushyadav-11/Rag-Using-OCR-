# import os
# from pathlib import Path

# from docling.document_converter import DocumentConverter, PdfFormatOption
# from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
# from docling.datamodel.base_models import InputFormat

# # -----------------------------
# # CONFIG
# # -----------------------------
# DATA_DIR = Path("data")        # Folder containing PDFs
# OUTPUT_DIR = Path("ocr_text")  # Folder to save .txt files

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # -----------------------------
# # OCR PIPELINE OPTIONS (Docling 2.65.0)
# # -----------------------------

# pipeline_options = PdfPipelineOptions()
# pipeline_options.do_ocr = True
# pipeline_options.do_table_structure = True
# pipeline_options.table_structure_options.do_cell_matching = True
# pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE


# # -----------------------------
# # DOCUMENT CONVERTER
# # -----------------------------
# converter = DocumentConverter(
#     format_options={
#         InputFormat.PDF: PdfFormatOption(
#             pipeline_options=pipeline_options
#         )
#     }
# )

# # -----------------------------
# # CONVERT & EXPORT TEXT
# # -----------------------------
# for file_path in DATA_DIR.iterdir():
#     if file_path.suffix.lower() != ".pdf":
#         print(f"Skipping non-PDF: {file_path.name}")
#         continue

#     print(f"OCR processing: {file_path.name}")

#     # Convert PDF with OCR
#     result = converter.convert(file_path)

#     # Output text file
#     output_file = OUTPUT_DIR / f"{file_path.stem}.txt"

#     with output_file.open("w", encoding="utf-8") as f:
#         for block in result.document.texts:
#             f.write(block.text)
#             f.write("\n\n")

#     print(f"Exported OCR text → {output_file}")

# print("\n✅ OCR text export completed.")

# import os
# from pathlib import Path
# import pandas as pd 

# from docling.document_converter import DocumentConverter, PdfFormatOption
# from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
# from docling.datamodel.base_models import InputFormat

# # -----------------------------
# # CONFIG
# # -----------------------------
# DATA_DIR = Path("data")        
# OUTPUT_DIR = Path("ocr_output")  # Renamed for clarity

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # -----------------------------
# # OCR PIPELINE OPTIONS
# # -----------------------------
# pipeline_options = PdfPipelineOptions()
# pipeline_options.do_ocr = True
# pipeline_options.do_table_structure = True
# pipeline_options.table_structure_options.do_cell_matching = True
# pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

# converter = DocumentConverter(
#     format_options={
#         InputFormat.PDF: PdfFormatOption(
#             pipeline_options=pipeline_options
#         )
#     }
# )

# # -----------------------------
# # CONVERT & EXPORT
# # -----------------------------
# for file_path in DATA_DIR.iterdir():
#     if file_path.suffix.lower() != ".pdf":
#         continue

#     print(f"OCR processing: {file_path.name}")
#     result = converter.convert(file_path)

#     # 1. Export standard text
#     text_output = OUTPUT_DIR / f"{file_path.stem}.txt"
#     with text_output.open("w", encoding="utf-8") as f:
#         for block in result.document.texts:
#             f.write(block.text + "\n\n")

#     # 2. NEW: Export detected tables
#     # Every table is an object with cell spans and row/col indices
#     for i, table in enumerate(result.document.tables):
#         # Convert to Pandas for clean structure
#         table_df = table.export_to_dataframe(doc=result.document)
        
#         # Save as CSV (best for data analysis)
#         csv_name = OUTPUT_DIR / f"{file_path.stem}_table_{i+1}.csv"
#         table_df.to_csv(csv_name, index=False, encoding="utf-8")
        
#         # Save as HTML (best for visual confirmation of borders/structure)
#         html_name = OUTPUT_DIR / f"{file_path.stem}_table_{i+1}.html"
#         with html_name.open("w", encoding="utf-8") as f:
#             f.write(table.export_to_html(doc=result.document))

#     print(f"Done: {file_path.name} ({len(result.document.tables)} tables found)")

# print("\n✅ Export completed. Check the 'ocr_output' folder for .txt, .csv, and .html files.")

import os
from pathlib import Path
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.datamodel.base_models import InputFormat

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = Path("data")
OUTPUT_DIR = Path("ocr_integrated_output")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# OCR PIPELINE OPTIONS (2025)
# -----------------------------
pipeline_options = PdfPipelineOptions()
pipeline_options.do_ocr = True
pipeline_options.do_table_structure = True
pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options
        )
    }
)

# -----------------------------
# CONVERT & EXPORT INTEGRATED FILE
# -----------------------------
for file_path in DATA_DIR.iterdir():
    if file_path.suffix.lower() != ".pdf":
        continue

    print(f"Processing integrated OCR: {file_path.name}")
    
    # 1. Convert PDF with OCR and Table detection
    result = converter.convert(file_path)

    # 2. Export to Markdown (this merges text and tables into one file)
    # This automatically handles the table structure and text layout
    markdown_content = result.document.export_to_markdown()

    # 3. Save to a single integrated .md file
    output_file = OUTPUT_DIR / f"{file_path.stem}_integrated.md"
    
    # Ensure UTF-8 encoding to avoid the UnicodeEncodeError ('\uf0b7', etc.)
    with output_file.open("w", encoding="utf-8") as f:
        f.write(markdown_content)

    print(f"✅ Integrated file saved → {output_file}")

print("\n🚀 All files processed. Open the .md files in a Markdown viewer or VS Code to see text and tables together.")

