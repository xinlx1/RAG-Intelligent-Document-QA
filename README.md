## 🧠 Engineering Insights & Trade-offs

Building a RAG system is more than just "connecting an LLM to a PDF." During development, I focused on solving two real-world challenges:

### 1. The "Lost in the Middle" Problem
Standard chunking often loses semantic meaning at the edges. I implemented **RecursiveCharacterTextSplitter** with a 200-character overlap. This ensures that when a sentence is split across chunks, the vector embedding still captures the full context from the preceding segment.

### 2. Retrieval Precision vs. Recall
I experimented with different top-k values in **FAISS**. While a higher `k` provides more context, it often introduces noise that leads to LLM hallucinations. I found that `k=4` with a similarity score threshold provides the best balance for technical documentation.

### 3. Cost & Latency Optimization
To reduce API costs and latency, I integrated a local caching layer for embeddings. If the same document is uploaded twice, the system skips the redundant embedding generation, significantly improving the user experience for repetitive queries.

## Future Roadmap (Informed by CAS Research)
Drawing from my experience at the **Chinese Academy of Sciences**, I plan to implement:
* **Hybrid Search:** Combining vector similarity with BM25 keyword search for better technical term matching.
* **RAGAS Integration:** Automated evaluation of Faithfulness and Answer Relevance to move beyond "vibes-based" testing.
