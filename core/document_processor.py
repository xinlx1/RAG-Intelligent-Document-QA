import logging
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.config import get_logger

logger = get_logger(__name__)

def process_pdf(
    file_path: str, 
    chunk_size: int = 800, 
    chunk_overlap: int = 150
) -> List[Document]:
    """
    Loads PDF and performs semantic chunking. Monitors character counts for telemetry.
    """
    try:
        logger.info(f"Starting ingestion: {file_path}")
        
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        logger.info(f"Ingestion Metrics: {len(documents)} pages, {total_chars} characters.")

        if not documents or total_chars == 0:
            logger.warning("No text extracted. Possible scanned image or encrypted file.")
            return []

        # Split documents using structural separators
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            strip_whitespace=True
        )
        chunks = text_splitter.split_documents(documents)
        
        logger.info(f"Successfully generated {len(chunks)} semantic chunks.")
        return chunks

    except Exception as e:
        logger.error(f"Failed to process document: {str(e)}")
        raise