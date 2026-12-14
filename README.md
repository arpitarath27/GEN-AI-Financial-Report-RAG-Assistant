# **Financial Report RAG Assistant**

## **1\. Project Overview**

Financial reports contain large volumes of structured and unstructured information, making it time-consuming to locate specific facts, figures and disclosures.

This project develops a Retrieval-Augmented Generation (RAG) Assistant that allows users to ask questions about the Infosys Annual Report FY2026 and receive answers grounded in the retrieved document content.

It combines document processing, information retrieval and Large Language Models (LLMs) to retrieve relevant passages, generate evidence-based responses and provide source citations. The system also supports abstention when the available evidence is insufficient to answer a question reliably.

## **2\. Project Objectives**

* Analyse the Infosys Annual Report FY2026.  
* Extract and preprocess information from the annual report.  
* Divide the document into manageable text chunks.  
* Generate vector representations for semantic retrieval.  
* Implement dense, lexical and hybrid retrieval approaches.  
* Retrieve relevant passages based on user queries.  
* Generate context-grounded answers using a Large Language Model.  
* Provide source citations to support generated answers.  
* Implement evidence-based abstention for unanswerable questions.  
* Evaluate retrieval performance, answer correctness and citation quality.  
* Develop an interactive application for querying the financial report.

## **3\. Dataset**

**Dataset:** Infosys Annual Report FY2026  
**Source:** Infosys Limited  
**Document:** Annual Report FY2026

The project uses the Infosys Annual Report as its primary knowledge source. The document contains financial statements, business information, corporate governance disclosures, management discussions and other company-related information.

**Data preparation:**

* The annual report PDF is used as the primary input document.  
* Text is extracted from the document for further processing.  
* Extracted content is divided into smaller chunks for retrieval.  
* Chunk information is retained to support source identification and citations.  
* The processed document content is used to build the retrieval index.

The project also uses a set of evaluation questions containing answerable and unanswerable queries to assess retrieval and answer-generation performance.

The original annual report is sourced from Infosys. Refer to `data/README.md` for dataset information and preparation details.

## **4\. Technologies Used**

* Python  
* Google Colab  
* Streamlit  
* Google Gemini API  
* Large Language Models (LLMs)  
* Retrieval-Augmented Generation (RAG)  
* FAISS  
* BM25 / Lexical Retrieval  
* Dense Vector Retrieval  
* Hybrid Retrieval  
* Pandas  
* NumPy  
* Pytest

## **5\. Project Workflow**

1. Annual report loading and document inspection.  
2. Text extraction and preprocessing.  
3. Document chunking and metadata preparation.  
4. Embedding generation and vector index creation.  
5. Dense retrieval implementation.  
6. Lexical retrieval implementation using BM25.  
7. Hybrid retrieval implementation.  
8. Retrieval performance comparison.  
9. Relevant context selection for user queries.  
10. LLM-based answer generation using retrieved evidence.  
11. Citation generation and evidence-based abstention.  
12. End-to-end evaluation using the evaluation question set.  
13. Results analysis and interactive application development.

## **6\. Retrieval and Generation Components**

**Dense Retrieval**

Uses vector embeddings to represent document chunks and retrieve semantically relevant passages based on the user's query.

**Lexical Retrieval (BM25)**

Uses keyword-based matching to identify relevant document passages. It is useful for retrieving exact financial terms, figures, names and phrases.

**Hybrid Retrieval**

Combines dense and lexical retrieval to use both semantic similarity and keyword relevance when retrieving document passages.

**Large Language Model (Gemini)**

Uses the retrieved document passages as context to generate natural-language answers. The model is instructed to rely on the available evidence and provide citations rather than generate unsupported information.

**Evidence-Based Abstention**

Allows the system to avoid answering when sufficient supporting information is not available in the retrieved context.

## **7\. Evaluation and Performance**

The system was evaluated using a set of 26 questions, consisting of 21 answerable and 5 unanswerable questions.

### **Retrieval Performance**

The retrieval approaches were compared using Mean Reciprocal Rank (MRR), Hit Rate at different K values and fact coverage.

| Metric | Dense | Lexical | Hybrid |
| :---- | :---- | :---- | :---- |
| MRR | 0.387 | 0.655 | 0.658 |
| Hit@1 | 0.286 | 0.429 | 0.524 |
| Hit@3 | 0.476 | 0.857 | 0.762 |
| Hit@5 | 0.571 | 0.905 | 0.905 |
| Hit@8 | 0.571 | 1.000 | 0.905 |
| Fact Coverage@8 | 0.667 | 0.929 | 0.905 |

Lexical retrieval achieved the strongest overall performance across several top-K retrieval and fact-coverage metrics, while hybrid retrieval achieved the highest MRR and Hit@1. These results show that keyword-based retrieval is particularly useful for financial documents containing specific figures, terminology and named entities.

### **End-to-End Answer Generation Performance**

The end-to-end evaluation was performed using the Gemini-based answer-generation pipeline.

| Evaluation Metric | Result |
| :---- | :---- |
| Total Questions | 26 |
| Answerable Questions | 21 |
| Unanswerable Questions | 5 |
| Automatic Answer Correctness | 81.0% |
| Mean Answer Fact Coverage | 82.5% |
| Valid Citation Rate | 100% |
| Cited Passages Containing Facts | 94.4% |
| Citation Hits on Gold Pages | 83.3% |
| Answers with Ungrounded Figures | 0 |
| Correct Abstention Rate | 100% |

The system achieved 81% automatic answer correctness on the answerable evaluation questions. It also correctly abstained on all five unanswerable questions.

These results demonstrate the usefulness of combining document retrieval with LLM-based answer generation, while also highlighting the importance of retrieval quality and evidence coverage.

## **8\. Question Answering**

The application allows users to ask natural-language questions about the Infosys Annual Report FY2026.

The system retrieves relevant passages, uses them as context for answer generation and provides citations to help users trace the information back to the source document.

**Example questions:**

* What was the consolidated revenue of Infosys in FY2026?  
* What was the operating margin during FY2026?  
* How many directors were on the board?  
* Who was the statutory auditor of the company?

The system is designed to provide evidence-based answers and abstain when the retrieved information does not sufficiently support a response.

## **9\. Repository Structure**

```
GEN-05-Financial-Report-RAG-Assistant/
│
├── data/
│   ├── index/
│   │   └── infosys-ar-26/
│   │       ├── chunks.jsonl
│   │       ├── faiss.index
│   │       └── index_meta.json
│   ├── evaluation_questions.json
│   ├── infosys-ar-26.pdf
│   └── README.md
│
├── notebooks/
│   └── financial_report_rag.ipynb
│
├── results/
│   ├── baseline/
│   │   ├── end_to_end_results.csv
│   │   ├── final_end_to_end_results.csv
│   │   └── retrieval_results.csv
│   │
│   ├── improved/
│   │   ├── end_to_end_checkpoint.jsonl
│   │   ├── end_to_end_results.csv
│   │   ├── evidence_in_index.csv
│   │   ├── manual_review_table.csv
│   │   ├── retrieval_comparison.csv
│   │   ├── retrieval_dense.csv
│   │   ├── retrieval_hybrid.csv
│   │   ├── retrieval_lexical.csv
│   │   ├── retrieval_lexical_only_offline.csv
│   │   └── retrieval_summary.json
│   └── README.md
│
├── reports/
│   └── GEN-05_Financial_Report_RAG_Assistant_Project_Report.pdf
│
├── src/
│   ├── __init__.py
│   ├── chunking.py
│   ├── config.py
│   ├── document_processing.py
│   ├── evaluation.py
│   ├── llm.py
│   ├── query_analysis.py
│   ├── rag_pipeline.py
│   └── retrieval.py
│
├── tests/
│   └── test_offline.py
│
├── .env.example
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

10\. How to Run

1. Clone or download this repository.  
2. Install the required Python dependencies using `requirements.txt`.  
3. Configure the required API credentials using the provided `.env.example` file.  
4. Ensure that the annual report and required document/index files are available in the configured project locations.  
5. Open the Jupyter notebook in Google Colab or Jupyter Notebook.  
6. Configure the project directory and document paths as required.  
7. Execute the notebook cells to perform document processing, retrieval, answer generation and evaluation.  
8. Run the interactive Streamlit application using:

```
streamlit run app.py
```

9\.  
Open the local application URL displayed in the terminal and start asking questions about the annual report.

**Note:** Access to the Gemini API requires a valid API key. API usage may be subject to rate limits and service availability.

## **11\. Limitations**

* The system is limited to the information available in the provided annual report.  
* Retrieval performance depends on document extraction, chunking and indexing quality.  
* Exact financial figures and named entities may be difficult to retrieve when relevant passages are not ranked sufficiently high.  
* The LLM may omit relevant details when information is spread across multiple passages.  
* Generated answers depend on the quality and completeness of the retrieved context.  
* Citation validity does not always guarantee that every statement is fully supported by the cited passage.  
* Evaluation results are based on a limited set of predefined questions.  
* The system has not been validated as a replacement for professional financial analysis or auditing.

## **12\. Future Improvements**

* Improve document chunking and metadata-based retrieval.  
* Experiment with advanced embedding models and reranking techniques.  
* Improve retrieval of tables, financial statements and numerical information.  
* Enhance multi-passage evidence aggregation.  
* Expand the evaluation dataset with more financial and governance-related questions.  
* Introduce more detailed human evaluation of answer correctness and citation quality.  
* Support multiple financial reports and comparison across financial years.  
* Improve the user interface and application deployment.  
* Explore more advanced LLM-based evaluation techniques.

## **13\. References**

* Infosys Limited – Annual Report FY2026.  
* Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.  
* Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.  
* FAISS Documentation: [https\://faiss.ai/](https://faiss.ai/)  
* Google Gemini API Documentation: [https\://ai.google.dev/gemini-api/docs](https://ai.google.dev/gemini-api/docs)  
* Streamlit Documentation: [https\://docs.streamlit.io/](https://docs.streamlit.io/)  
* Python Documentation: [https\://docs.python.org/3/](https://docs.python.org/3/)  
* Pandas Documentation: [https\://pandas.pydata.org/docs/](https://pandas.pydata.org/docs/)

**Project Category:** Generative AI  
**Domain:** Financial Document Question Answering / Retrieval-Augmented Generation (RAG)  
**Project Type:** LLM-based Document Intelligence Assistant

&nbsp;