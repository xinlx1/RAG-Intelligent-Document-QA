import os
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from core.config import get_logger
 
logger = get_logger(__name__)

def get_vector_store(chunks: List[Document], persist_dir: str = "faiss_index") -> FAISS:
    """
    Manages vector database lifecycle using local HuggingFace embeddings.
    """
    # Optimized Chinese-English bilingual model
    embeddings = HuggingFaceEmbeddings(
        model_name="shibing624/text2vec-base-chinese",
        cache_folder="./model_cache"
    )

    # Load existing index if available
    if os.path.exists(persist_dir):
        logger.info(f"Loading existing FAISS index from '{persist_dir}'...")
        try:
            return FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)
        except Exception as e:
            logger.warning(f"Reload failed, re-indexing: {str(e)}")

    if not chunks:
        raise ValueError("Indexing failed: Chunk list is empty.")

    # Generate new index on CPU
    logger.info(f"Computing embeddings for {len(chunks)} chunks...")
    try:
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(persist_dir)
        logger.info("Vector store persisted successfully.")
        return vector_store
    except Exception as e:
        logger.error(f"Embedding pipeline crashed: {str(e)}")
        raise