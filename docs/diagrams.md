# D2 Architecture & Component Flow Diagrams (Mermaid Source)

## 1. Overall System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion & Indexing (L6 Prep & L6)"]
        PDF["data/corpus/ (10-15 PDFs) - Member 2"] --> ING["PyMuPDF Ingestion & Chunker (src/ingestion.py) - Member 2"]
        ING --> IDX["all-MiniLM-L6-v2 + FAISS IndexFlatIP (src/retriever.py) - Member 3"]
    end

    subgraph Runtime["Online Conversational RAG Runtime (L1-L3, L6, L7-L8)"]
        UI["Streamlit UI (app.py & session_state.py) - Member 4"] <--> ORCH["ConversationOrchestrator (src/orchestrator.py) - Rajat"]
        ORCH <-->|Read / Write Turn History| STATE[("Multi-Turn History State")]
        ORCH -->|Rewritten Query| RET["SemanticPaperRetriever.search() - Member 3"]
        IDX -.-> RET
        RET -->|Top-k Chunks + Scores| RAG["GroundedRAGGenerator & Citation Validator (src/rag_generator.py) - Rajat"]
        RAG -->|Verified RAGResponse| ORCH
    end
```

## 2. Component-Level Flow & State Read/Write Lifecycle

```mermaid
flowchart TD
    U["User Input (app.py)"] --> V["Orchestrator.validate_input()"]
    V -->|Invalid / Empty| ERR["Return Validation Error (No Retrieval)"]
    V -->|Valid Query| RW["Orchestrator.contextualize_query()"]
    STATE[("Conversation History State")] -->|READ prior turns| RW
    RW --> RET["SemanticPaperRetriever.search(top_k=4)"]
    RET -->|Missing Index| IDXERR["Return Safe Index Error"]
    RET -->|RetrievedChunk[]| FILT["Filter score >= 0.25"]
    FILT -->|No chunk >= 0.25| ABS["Abstain: Insufficient Evidence"]
    FILT -->|Relevant Chunks| GEN["LLM Synthesis / Offline Extractive Fallback"]
    GEN --> VAL["validate_citations() Regex Verification"]
    VAL --> WRITE["Orchestrator._append_turn()"]
    WRITE -->|WRITE user & assistant turns| STATE
    WRITE --> OUT["Return RAGResponse to Streamlit UI"]
```
