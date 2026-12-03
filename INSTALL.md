# Knowledge graph + agent update (with the ICD-10 demo case)

1. (Skip if you already did) keep your old app as a baseline:   cp app.py app_classic.py
2. Copy these 6 files into the pdf-chatbot folder (replace the old ones):
   llm_utils.py  graph_store.py  graph_build.py  agent.py  app.py  evaluate.py
3. Install the one new library:        python -m pip install networkx
   and add "networkx" to requirements.txt, and "kg_store/" to .gitignore
4. Copy the folders sample_case/ and contradiction_test/ into the project (fictional data, safe to commit).
5. Run:                                streamlit run app.py
   Baseline for comparison:            streamlit run app_classic.py --server.port 8502

Demo: upload the 9 PDFs from sample_case, choose "Clinical records and coding", click "Build knowledge graph",
then click "Ask the ICD-10 demo question". Score the answer with Case_Answer_Key.pdf.

New in this version
- Document type selector (General or Clinical records and coding) that tunes extraction
- Tools: get_document_facts (all facts from one document) and compare_evidence (a topic across documents)
- Audit-style answers: supporting evidence, contradictions, conclusion, rejected alternatives, requirements checklist
- ICD-style codes (anything containing digits) are never fuzzy-merged, so K35.80 and K35.890 stay separate

Optional .env settings: KG_CHAT_MODEL (override the model), KG_MIN_INTERVAL (seconds between model calls, default 3)

Score-improvement update
- Extraction is fact-checked against the page text: code definitions are copied from the page line, unsupported facts are dropped
- Tool results now show the supporting quote next to every fact
- The agent follows a stricter audit checklist (copy definitions word for word, apply every rule, check each requirement)
- "Double-check answers against the evidence" option (one extra model call) corrects misread codes, numbers and sources
- evaluate.py runs the demo question several times and scores each answer with a judge model:
    python evaluate.py --system graph --runs 3
    python evaluate.py --system classic --runs 3 --classic-k 5
- IMPORTANT: rebuild the graph after updating (the extraction prompt changed, so cached results are not reused)

Quota update
- A daily free-tier limit now stops the app immediately with a clear message (waiting a minute cannot fix a daily limit)
- New optional .env settings, so graph building and answering can use different models (each model has its own daily quota):
    KG_EXTRACT_MODEL=<model used to build the graph>
    KG_CHAT_MODEL=<model used to answer questions>
- Check your real limits and usage at https://ai.dev/rate-limit

Audit-quality update
- New tool get_rules_and_requirements: lists every rule, requirement and definition with its source quote
- Audit-style questions now get a fixed report layout: Supporting evidence, Contradicting or missing evidence, Rules applied,
  Agreement across documents (contradiction vs discrepancy), Conclusion ("Best answer: ..." on one line), Alternatives considered,
  Requirements checklist
- The "Double-check answers" option now also fills in any missing required section (one extra model call only when something is missing)
- Rebuild is NOT required for this update (only the agent changed), but the earlier "rebuild" notes still apply if you have not rebuilt yet

Chunk-size experiment (classic RAG, retrieval only, no chat-model calls)
- Files: chunk_experiment.py, chunk_questions_sample.json, sample_case_long/ (longer version of the nine-document case)
- Offline keyword baseline (no API):   python chunk_experiment.py --pdfs sample_case_long --embedder tfidf
- Cost check for real embeddings:      python chunk_experiment.py --pdfs sample_case_long --embedder gemini --dry-run
- Real Gemini embeddings (about 94 requests, cached on disk): python chunk_experiment.py --pdfs sample_case_long --embedder gemini
- Your own PDFs: write a questions file in the same format and add --questions your_file.json --max-pages 30
- Results are saved as chunk_exp_results.csv and chunk_exp_results.json
