# Experiments

All numbers below were measured on my own machine (CPU only, no GPU) with `experiments.py`
and the scripts described here. The sample is small, so treat the results as indications rather than proof.

## Setup

- **Corpus**: 2 personal reports in French (PDF, 15 pages in total). They are not published.
- **Test questions**: 7 questions in French. 5 can be answered from the documents, 2 are out of scope:
  1. *Dans quels pays je cherche un stage ?* ("Which countries am I looking for an internship in?")
  2. *Quel est mon archétype principal ?* ("What is my main archetype?")
  3. *Quels outils j'utilise dans le projet SDTD ?* ("Which tools do I use in the SDTD project?")
  4. *Où ai-je fait ma classe préparatoire ?* ("Where did I do my preparatory classes?")
  5. *Qu'est-ce que le MLOps ?* ("What is MLOps?")
  6. *Quelle est la capitale du Japon ?* ("What is the capital of Japan?"), out of scope
  7. *Quel est mon plat préféré ?* ("What is my favourite dish?"), out of scope
- **How results are judged**, automatically, with keywords stored in `eval_questions.json`:
  - a chunk is *relevant* if it contains a keyword of the answer (e.g. the name of a country);
  - an answer is *correct* if it contains the expected keywords, or, for an out-of-scope
    question, if it is the refusal sentence *"Cette information n'est pas dans les documents."*
  - I also read every answer by hand to check the automatic judgement. It agreed every time.
- **Distances** are cosine distances: 0 means the same meaning, and a higher value means a less related chunk.
  The original code used ChromaDB's default L2 distance. Ollama returns normalised vectors (norm = 1.000),
  so the cosine distance is L2² / 2, and I converted the old numbers to keep everything comparable.
- **LLM**: Llama 3.2 3B through Ollama, temperature 0.

## 1. Before / after: search quality

### Before: original code (commit `b639be1`, k = 3, no filtering, no threshold)

| Question | nomic-embed-text: rank of first relevant chunk | bge-m3: rank of first relevant chunk | bge-m3: useless chunks in top 3 |
|---|---|---|---|
| Countries for the internship | **8** (not sent to the LLM) | 1 | table of contents (#3) |
| Main archetype | 2 | 2 | – |
| Tools of the SDTD project | 1 | 1 | – |
| Preparatory classes | 1 | 1 | – |
| What is MLOps | 1 | 1 | table of contents (#2) |
| Capital of Japan (out of scope) | – | – | 18-character fragment (#1) |
| Favourite dish (out of scope) | – | – | – |

Observations:

- **nomic-embed-text misses the most important question.** For "Dans quels pays je cherche un stage ?",
  the passage that answers it only comes 8th, so with k = 3 the LLM never sees it.
- **nomic-embed-text's distances cannot be used for a threshold.** The best chunk of an answerable question is
  at 0.20–0.36, and the best chunk of an out-of-scope question at 0.34–0.44: the two ranges overlap.
- **bge-m3 finds every answer in the top 2 and separates the questions much better.** Relevant chunks are at
  0.33–0.39, out-of-scope questions start at 0.52. But useless chunks still come back: the table of contents
  (dotted lines) for 2 questions out of 7, and an 18-character sentence fragment for one.
- The cover page also came back on some questions during development. It does not appear in the top 3 of
  these 7 questions, so I have no number for it.

### What I changed

1. **Embedding model**: `bge-m3` (multilingual) instead of `nomic-embed-text`, which was trained mostly on English text.
2. **Chunk filtering at indexing time.** A chunk is dropped if it is shorter than 300 characters (this removes
   the cover page, 222 characters) or if fewer than 50 % of its characters are letters (this removes the table of
   contents, which has 17–22 % letters, while normal text has 78–82 %).
3. **Fixed splitting.** The original `split_text` produced a tiny duplicated chunk at the end of some pages,
   like the 18-character fragment. The last piece is now merged into the previous chunk when it is too short.
4. **Distance threshold.** A chunk farther than 0.45 is never sent to the LLM, and when no chunk passes, the
   LLM is not called at all. I chose 0.45 between the farthest relevant chunk (0.42) and the closest
   out-of-scope chunk (0.52).

### After

- 50 → **41 chunks** in the database: the table of contents, the cover page and the tail fragments are gone.
- Every answerable question gets its relevant chunk at rank 1 or 2, and that chunk is sent to the LLM (5/5).
- No useless chunk in the results anymore.
- Both out-of-scope questions are refused without calling the LLM (2/2).

## 2. Comparing configurations

Same 7 questions. Each configuration is indexed in a fresh in-memory database
(overlap = 10 % of `chunk_size`). k = chunks retrieved, n = maximum number of chunks sent to the LLM.

| Embedding | chunk_size | k / n | Threshold | Re-ranking | Chunks in DB | Right chunk sent | Avg rank of right chunk | Avg distance of right chunk | Out-of-scope refused | Avg chunks sent | Correct answers | Avg time per question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nomic-embed-text | 1000 | 3 / 3 | none | no | 41 | 4/5 | 1.2 | 0.274 | 0/2 | 3.0 | 6/7 | 26.8 s |
| bge-m3 | 1000 | 3 / 3 | none | no | 41 | 5/5 | 1.2 | 0.359 | 0/2 | 3.0 | 7/7 | 16.6 s |
| bge-m3 | 1000 | 3 / 3 | 0.45 | no | 41 | 5/5 | 1.2 | 0.359 | 2/2 | 1.1 | 7/7 | 7.2 s |
| bge-m3 | 1000 | 10 / 3 | 0.45 | no | 41 | 5/5 | 1.2 | 0.359 | 2/2 | 1.1 | 7/7 | 4.9 s |
| **bge-m3** | **1000** | **10 / 3** | **0.45** | **yes** | 41 | 5/5 | 1.2 | 0.359 | 2/2 | 1.1 | **7/7** | 5.0 s |
| bge-m3 | 500 | 10 / 3 | 0.45 | yes | 77 | 4/5 | 1.6 | 0.380 | 2/2 | 1.3 | 6/7 | 8.6 s |
| bge-m3 | 2000 | 10 / 3 | 0.45 | yes | 24 | 5/5 | 1.2 | 0.371 | 2/2 | 0.9 | 7/7 | 10.5 s |
| bge-m3 | 1000 | 10 / 1 | 0.45 | yes | 41 | 4/5 | 1.2 | 0.359 | 2/2 | 0.7 | 6/7 | 6.1 s |
| bge-m3 | 1000 | 10 / 5 | 0.45 | yes | 41 | 5/5 | 1.2 | 0.359 | 2/2 | 1.1 | 7/7 | 6.3 s |

In bold: the default configuration of the app.
"Out-of-scope refused" means that no chunk at all was sent to the LLM.
"Avg rank" only counts the questions where the right chunk is among the k candidates.
Times include the search and the generation by the LLM on CPU, and vary from run to run. The first row also includes loading the models.

What I learn from it:

- **Embedding model.** With the same filtering, nomic-embed-text still misses the internship question.
  The LLM then answers that the information is not in the documents (6/7). bge-m3 gets 7/7.
- **Threshold.** It does not change the correctness here: without it, Llama already refused the two
  out-of-scope questions. But it sends far less text to the LLM (3.0 → 1.1 chunks on average) and divides
  the response time by about 2.3 (16.6 s → 7.2 s). Out-of-scope questions are answered instantly, without the LLM.
- **chunk_size 500.** For the SDTD question, the list of tools ends up in a chunk that is too far away.
  The LLM gets a neighbouring chunk and answers that the tools are not mentioned (6/7).
- **chunk_size 2000.** Correct (7/7), with fewer and longer chunks, so the prompt is longer and the answers are slower (10.5 s).
- **n = 1.** For the archetype question, the chunk with the answer is 2nd and is not sent.
  The LLM then **invents** an archetype that does not exist in the documents. This is the risk of giving the LLM too little context.
- **n = 5 vs n = 3.** Identical. The threshold already keeps at most 3 chunks for these questions.
- **Re-ranking.** It changed nothing: the chunks sent are the same for all 7 questions, and for 3 more I tried
  (see below). The chunks that pass the threshold are already in the right order, and their lexical scores are close.
  I keep it as an option in the app, but I cannot claim a measured gain.

## 3. Failures found on extra questions

I also tried 3 extra questions, without the LLM, to look for weak spots:

| Question | What happens | Why |
|---|---|---|
| *Qu'est-ce que la conteneurisation ?* ("What is containerisation?") | Refused, although the answer is in the documents | The right chunk is ranked 1st, but at distance 0.484, above the 0.45 threshold. A threshold of 0.50 would accept it and still refuse the out-of-scope questions (0.525 and more), but this margin is small. |
| *Avec qui suis-je parti à l'ENSGSI ?* ("Who did I go to ENSGSI with?") | Wrong chunks sent | The right chunk is 6th (distance 0.446). Re-ranking does not move it up: its lexical score is the same as the others'. |
| *Quel cours m'a le plus appris sur moi-même ?* ("Which course taught me the most about myself?") | Wrong chunks sent | The chunk with the answer is not even in the top 10. It covers several topics, so its embedding does not match this precise question well. |

## Default configuration

bge-m3, `chunk_size` 1000 with an overlap of 100, k = 10, n = 3, threshold 0.45, re-ranking on.
It gets 7/7 on the test questions. The extra questions show that the threshold and the chunk boundaries
are still the main sources of error.
