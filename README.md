# RAG-Local: ask questions about your own PDFs, 100 % local

A Retrieval-Augmented Generation (RAG) assistant that answers questions about your PDF documents and shows its sources.
Everything runs on your machine: embeddings and generation go through [Ollama](https://ollama.com), so no document ever leaves your computer.
It was built for, and tested on, documents written in French.

<!-- Screenshot or GIF of the interface: add it here, e.g. ![Interface](docs/screenshot.png) -->

## How it works

```mermaid
flowchart LR
    A[PDF files] --> B[Text extraction<br/>pypdf]
    B --> C[Chunks<br/>1000 chars, filtered]
    C --> D[Embeddings<br/>bge-m3]
    D --> E[(ChromaDB)]
    Q[Question] --> F[Search<br/>k nearest chunks]
    E --> F
    F --> G[Distance threshold<br/>+ re-ranking]
    G --> H[Context<br/>n best chunks]
    H --> I[LLM<br/>Llama 3.2 3B]
    I --> J[Answer + sources]
```

1. **Indexing** (`python reindex.py`): each PDF page is extracted and split into overlapping chunks
   (1000 characters, 100 shared between neighbours). Chunks without useful content (cover page, table of contents)
   are dropped. Each chunk is turned into a vector by `bge-m3` and stored in ChromaDB with its source and page.
2. **Search**: the question is embedded with the same model, and ChromaDB returns the *k* closest chunks
   (cosine distance). Chunks farther than a threshold are discarded. The rest are re-ranked with a score that mixes
   semantic similarity (70 %) and the share of the question's words found in the chunk (30 %).
3. **Generation**: the *n* best chunks are put in the prompt, each with its source, and Llama 3.2 3B answers
   only from this context. If no chunk is close enough, the app answers that the information is not in the
   documents, without calling the LLM.

The Streamlit interface lets you change *k*, *n*, the threshold and re-ranking, and shows the distance and scores of every retrieved chunk.

## Tech stack

- **Python**
- **Ollama**: `llama3.2:3b` for generation, `bge-m3` for embeddings
- **ChromaDB**: vector database, stored on disk
- **pypdf**: text extraction
- **Streamlit**: web interface

## Getting started

Requirements: Python 3 (tested with 3.14) and [Ollama](https://ollama.com/download) installed and running.

```bash
# 1. Clone the repository and create a virtual environment
git clone https://github.com/ArthurFRD/RAG-Local.git
cd RAG-Local
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Download the models (about 3.2 GB in total)
ollama pull llama3.2:3b
ollama pull bge-m3

# 3. Install the Python dependencies
pip install -r requirements.txt

# 4. Put your own PDF files in documents/

# 5. Build the vector database (run it again whenever documents/ changes)
python reindex.py

# 6. Start the interface, then open http://localhost:8501
streamlit run app.py
```

Optional tools:
- `streamlit run voir_base.py` shows every chunk stored in the database.
- `python experiments.py` compares several configurations on your own test questions
  (copy `eval_questions.example.json` to `eval_questions.json` and adapt it; add `--no-llm` to test the search only).

## What I observed and improved

I tested the search on its own, without the LLM, with 7 questions: 5 answered in my documents and 2 out of scope.
Full details and method are in [experiments.md](experiments.md).

- **French text with `nomic-embed-text`.** For "Dans quels pays je cherche un stage ?" ("Which countries am I
  looking for an internship in?"), the passage with the answer was only ranked **8th**, so with k = 3 the LLM
  never saw it. Its distances were also useless for filtering: relevant and out-of-scope questions fell in
  overlapping ranges (0.20–0.36 vs 0.34–0.44).
- **Switching to `bge-m3`**, a multilingual model: every answer is now in the top 2, and out-of-scope questions are
  clearly farther away (0.52 and more, against 0.42 at most for relevant chunks). Correct answers: **6/7 → 7/7**.
- **Cover page and table of contents.** The table of contents (dotted lines) still came back in the top 3 for 2
  questions out of 7, and the cover page sometimes appeared during development. Chunks shorter than 300 characters
  or with fewer than 50 % letters are now dropped at indexing time. I also fixed the splitting, which produced tiny
  duplicated fragments at the end of pages. Result: 50 → 41 chunks, and no useless chunk in the results.
- **Distance threshold (0.45).** Chunks farther than that are never sent to the LLM. On the test questions, the
  average context went from 3.0 to 1.1 chunks, the average response time from 16.6 s to 7.2 s (on CPU), and both
  out-of-scope questions are refused instantly.
- **Re-ranking.** Implemented, but it made **no measurable difference** on my questions: the chunks sent were the
  same with and without it.
- **Chunk size and n.** With `chunk_size` 500, one answer was cut off and missed (6/7). With 2000, results were
  correct but slower. With n = 1, the LLM made up an answer because the right chunk was ranked 2nd.
  I kept 1000 characters, k = 10 and n = 3.

## Limitations and next steps

- **Small evaluation.** 2 documents and 10 questions in total. Extra questions showed real failures: the threshold
  rejected a correct chunk at distance 0.484, and some answers sit in chunks that cover too many topics to be found.
- **Fixed-size splitting.** Chunks are cut every 1000 characters, sometimes in the middle of a sentence. Splitting on
  sentences or paragraphs would probably help.
- **Threshold tuned by hand** on a few questions. It should be validated on more data.
- **Automatic evaluation of answers.** Correctness is judged here by keywords. A larger question set, or an
  LLM-as-a-judge, would give more reliable numbers.
- **LLM option.** Llama 3.2 3B is small: it runs on a laptop, but its answers are basic. An option to use the
  Claude API instead (when documents can be sent to a cloud service) would improve the answers.
- **Packaging.** A Dockerfile, to run the app and Ollama without manual installation.
- **Single-question interface.** There is no conversation memory between questions.

## Origin

I started this project during the generative AI workshops run by Meritis and Ensimag (workshop 4,
"Building a RAG system"), then continued it on my own. I finished the workshop's advanced steps (configurable k and n,
distances shown in the interface, simple re-ranking), then investigated why the search failed on French text. That work
led to the multilingual model, the chunk filtering, the distance threshold and the experiments described above.
