from langchain_openai import ChatOpenAI
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from core.config import get_logger

logger = get_logger(__name__)

def build_qa_chain(vector_store):
    """
    Builds a memory-aware Conversational Retrieval Chain with streaming enabled.
    """
    logger.info("Configuring DeepSeek LLM with streaming and memory...")
    
    try:
        # 1. Answer Generation Prompt
        qa_template = """
        You are a Professional Assistant. Use the following [Context] to answer the user's question.
        
        Rules:
        1. Base your answer strictly on the [Context]. 
        2. If the context is missing info, say you don't know. 
        3. Professional tone and concise delivery are mandatory.

        [Context]:
        {context}
        
        [Chat History]:
        {chat_history}
        
        [User Question]:
        {question}
        
        Answer:
        """
        QA_PROMPT = PromptTemplate(
            template=qa_template, 
            input_variables=["context", "chat_history", "question"]
        )

        # 2. Standalone Question Prompt (Memory Logic)
        condense_template = """
        Given chat history and a follow-up, rephrase it as a standalone question.
        History: {chat_history}
        Follow-up: {question}
        Standalone:
        """
        CONDENSE_PROMPT = PromptTemplate.from_template(condense_template)

        # 3. Conversational Chain with Streaming
        return ConversationalRetrievalChain.from_llm(
            llm=ChatOpenAI(model_name="deepseek-chat", temperature=0, streaming=True),
            retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
            combine_docs_chain_kwargs={"prompt": QA_PROMPT},
            condense_question_prompt=CONDENSE_PROMPT,
            return_source_documents=True,
            get_chat_history=lambda h : h
        )
        
    except Exception as e:
        logger.error(f"Chain assembly failed: {str(e)}")
        raise