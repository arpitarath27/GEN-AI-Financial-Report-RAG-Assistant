# results/

| Folder / file | What it is | Origin |
|---|---|---|
| `baseline/` | Original dense-only run (retrieval + end-to-end CSVs) | Produced in your Colab before the corrections |
| `improved/retrieval_lexical_only_offline.csv`, `retrieval_summary.json` | Retrieval metrics of the keyword + prior retriever on the 26 questions, no embeddings | **Measured here** (offline sandbox) |
| `improved/evidence_in_index.csv` | Are the key facts inside the chunks of the gold pages? (21/21 yes) | **Measured here** |
| `improved/retrieval_{dense,lexical,hybrid}.csv`, `retrieval_comparison.csv` | Full 3-way comparison | Written by notebook section 8.2 **when you run it in Colab** |
| `improved/end_to_end_results.csv`, `manual_review_table.csv` | Gemini end-to-end answers and scoring | Written by notebook section 8.3 **when you run it with your API key** (not produced here) |

No end-to-end Gemini result and no hybrid (bge + BM25) retrieval result was produced in the build environment (no API key, no access to the embedding-model host).
