# **Data Documentation**

## **1\. Dataset / Knowledge Base Overview**

This project uses the **Infosys Integrated Annual Report 2025–26** as its primary knowledge base.

The annual report contains financial statements, business performance information, management commentary, and other corporate disclosures. It is used as the source document for the Retrieval-Augmented Generation (RAG) system.

* **Source Document:** Infosys Integrated Annual Report 2025–26  
* **Document Format:** PDF  
* **Document Name:** `Infosys-AR-26.pdf`  
* **Domain:** Finance  
* **Purpose:** To answer questions about the company's financial performance and other report-related information using retrieved evidence and citations.

## **2\. Data Source**

The annual report PDF serves as the primary source of information for the project.

The document is stored locally in the `data/` directory and is used for document extraction, chunking, indexing, and retrieval.

All generated answers are intended to be grounded in the information available in this report.

## **3\. Data Directory Structure**

The `data/` directory contains the original annual report, evaluation questions, and the processed retrieval index.

```
data/
│
├── index/
│   ├── chunks.jsonl
│   ├── faiss.index
│   └── index_meta.json
│
├── evaluation_questions.json
├── Infosys-AR-26.pdf
└── README.md
```

## **4\. Document Processing**

The annual report is processed to make its contents suitable for retrieval.

The processing workflow includes:

* Extracting text and relevant information from the PDF.  
* Dividing the extracted content into smaller chunks.  
* Preparing the chunks for embedding and retrieval.  
* Creating a FAISS index to support similarity-based document retrieval.  
* Maintaining metadata associated with the indexed content to support source identification and citations.

## **5\. Processed Data Files**

The `index/` directory contains the processed document data and retrieval artefacts.

| File | Description |
| :---- | :---- |
| `chunks.jsonl` | Stores the extracted document chunks used for retrieval. |
| `faiss.index` | Stores the FAISS vector index used for similarity-based retrieval. |
| `index_meta.json` | Stores metadata associated with the document index. |

Other files in the `data/` directory:

| File | Description |
| :---- | :---- |
| `Infosys-AR-26.pdf` | Original Infosys Integrated Annual Report 2025–26. |
| `evaluation_questions.json` | Contains questions used to evaluate the RAG system. |

## **6\. Reproducibility Notes**

* The original annual report is retained in PDF format as the source knowledge base.  
* Processed document chunks and the FAISS index are stored in the `index/` directory.  
* Evaluation questions are maintained separately in `evaluation_questions.json`.  
* The stored index artefacts are used by the application for document retrieval.  
* The original PDF and processed index should be kept together to maintain consistency between the source document and its retrieval data.

## **7\. Data Usage**

The annual report is used strictly as a reference document for educational and project purposes.

The system retrieves relevant information from the report to generate evidence-grounded responses. It is not intended to provide financial or investment advice.

Refer to the original Infosys annual report for the source information and applicable usage conditions.

&nbsp;