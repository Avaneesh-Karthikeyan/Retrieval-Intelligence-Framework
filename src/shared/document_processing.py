# From src.shared.document_processing.py
import fitz  # PyMuPDF
from typing import List, Dict, Any
from src.shared.document_processing import clean_text

def load_pdf(file_path: str) -> List[Dict[str, Any]]:
    """
    Loads a PDF file and extracts text page by page.
    Returns a list of dictionaries containing page text and metadata.
    """
    doc = fitz.open(file_path)
    pages = []
    
    # Extract document level metadata
    doc_metadata = doc.metadata or {}
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        cleaned_text = clean_text(text)
        
        page_info = {
            "page_num": page_num + 1,  # 1-indexed
            "text": cleaned_text,
            "source": file_path,
            "doc_metadata": doc_metadata
        }
        pages.append(page_info)
        
    doc.close()
    return pages

# From src.shared.document_processing.py
import re

def clean_text(text: str) -> str:
    """
    Cleans extracted text by removing noisy whitespace and normalizing.
    Preserves semantic meaning.
    """
    if not text:
        return ""
    
    # Remove null bytes
    text = text.replace('\x00', '')
    # Replace multiple newlines with a single newline
    text = re.sub(r'\n+', '\n', text)
    # Replace multiple spaces with a single space
    text = re.sub(r' +', ' ', text)
    # Strip leading/trailing whitespace
    return text.strip()

