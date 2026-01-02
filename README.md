Document Question Answering using RAG



This project implements a Retrieval-Augmented Generation (RAG) pipeline to answer questions over a set of research papers.

The system retrieves relevant document chunks using semantic search and generates grounded answers using an open-source language model.



Project Overview



Large language models may hallucinate when answering questions without access to external knowledge.

This project addresses that by retrieving relevant document content first, and then using it to guide answer generation.



The pipeline was tested on IEEE research papers related to MEC and VNF placement.



System Pipeline



Load research papers in PDF format



Extract text from PDFs using pypdf



Split text into overlapping chunks



Generate embeddings for each chunk



Store embeddings in a FAISS vector database



Retrieve top-k relevant chunks for a query



Generate an answer using a lightweight open-source LLM



Return the answer along with source documents



Tech Stack



Python



LangChain



FAISS (Vector Database)



Sentence Transformers (Embeddings)



HuggingFace Transformers



pypdf



Jupyter Notebook



Project Structure

RAG\_doc\_QA/

├── data/

│   ├── research\_paper\_1.pdf

│   └── research\_paper\_2.pdf

│

├── src/

│   ├── loader.py        # PDF text extraction and splitting

│   ├── vectorstore.py  # Embedding generation and FAISS indexing

│   └── qa.py            # Retrieval and answer generation

│

├── notebooks/

│   └── rag\_test.ipynb   # End-to-end RAG execution

│

├── README.md

└── requirements.txt



Key Features



End-to-end RAG pipeline implementation



Semantic search using FAISS



Grounded answers with source documents



Fully local execution (no paid APIs required)



Modular and extendable design



Limitations



A lightweight open-source language model is used for local inference, so answer quality may be limited.



Performance and response quality can be improved by using larger instruction-tuned or hosted LLMs.



Future Improvements



Replace the local model with a stronger instruction-tuned LLM



Deploy the pipeline using FastAPI



Add evaluation metrics for retrieval and generation quality



Support larger document collections

