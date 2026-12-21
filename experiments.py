"""Compare plusieurs réglages du pipeline sur les mêmes questions.

Les questions viennent de eval_questions.json (non publié : il décrit le contenu des
documents ; voir eval_questions.example.json pour le format). Pour chaque question :
- chunk_keyword : mot présent dans les chunks qui contiennent la réponse
  (null pour une question hors sujet, à laquelle aucun chunk ne devrait répondre) ;
- answer_keywords : mots que la réponse du LLM doit contenir pour être jugée correcte.

Chaque réglage est indexé dans une base en mémoire : chroma_db/ n'est pas modifié.
(Importer rag ouvre chroma_db/ en lecture, sans le modifier.)
Usage : python experiments.py [--no-llm]
"""

import json
import sys
import time

import chromadb

import rag
from llm import PAS_DE_REPONSE

CONFIGS = [
    # (modèle d'embedding, chunk_size, k, n, max_distance, re-ranking)
    ("nomic-embed-text", 1000, 3, 3, 2.0, False),
    ("bge-m3", 1000, 3, 3, 2.0, False),
    ("bge-m3", 1000, 3, 3, rag.DISTANCE_MAX, False),
    ("bge-m3", 1000, 10, 3, rag.DISTANCE_MAX, False),
    ("bge-m3", 1000, 10, 3, rag.DISTANCE_MAX, True),
    ("bge-m3", 500, 10, 3, rag.DISTANCE_MAX, True),
    ("bge-m3", 2000, 10, 3, rag.DISTANCE_MAX, True),
    ("bge-m3", 1000, 10, 1, rag.DISTANCE_MAX, True),
    ("bge-m3", 1000, 10, 5, rag.DISTANCE_MAX, True),
]


def is_correct(answer, answer_keywords):
    answer = answer.lower()
    if answer_keywords is None:  # question hors sujet : on attend un refus
        return PAS_DE_REPONSE.lower().rstrip(".") in answer
    return all(word in answer for word in answer_keywords)


def run_config(questions, model, chunk_size, k, n, max_distance, rerank, use_llm):
    # On remplace la collection et le modèle globaux de rag.py par ceux de l'expérience.
    rag.MODELE_EMBEDDING = model
    client = chromadb.EphemeralClient()
    if "experience" in [c.name for c in client.list_collections()]:
        client.delete_collection("experience")
    rag.collection = client.create_collection(
        "experience", configuration={"hnsw": {"space": "cosine"}}
    )
    nb_chunks = rag.index_documents(chunk_size, chunk_size // 10)

    rows = []
    for q in questions:
        start = time.time()
        if use_llm:
            answer, candidates = rag.ask_rag(q["question"], k, n, max_distance, rerank)
        else:
            results = rag.retrieve(q["question"], k)
            candidates = rag.rerank(q["question"], results, n, max_distance, rerank)
        sent = [c for c in candidates if c["envoye"]]
        row = {"question": q["question"], "sent": len(sent)}
        if q["chunk_keyword"]:
            relevant = [c for c in candidates if q["chunk_keyword"] in c["texte"].lower()]
            row["rank"] = next(
                (i + 1 for i, c in enumerate(candidates) if c in relevant), None
            )
            row["found"] = any(c in relevant for c in sent)
            row["best_distance"] = min((c["distance"] for c in relevant), default=None)
        else:
            row["rejected"] = not sent
        if use_llm:
            row["seconds"] = time.time() - start
            row["answer"] = answer
            row["correct"] = is_correct(answer, q["answer_keywords"])
        rows.append(row)
    return nb_chunks, rows


def summary_line(config, nb_chunks, rows, use_llm):
    model, chunk_size, k, n, max_distance, rerank = config
    in_scope = [r for r in rows if "found" in r]
    out_scope = [r for r in rows if "rejected" in r]
    ranks = [r["rank"] for r in in_scope if r["rank"]]
    distances = [r["best_distance"] for r in in_scope if r["best_distance"] is not None]
    threshold = "none" if max_distance >= 2 else f"{max_distance:.2f}"
    cells = [
        model,
        str(chunk_size),
        f"{k} / {n}",
        threshold,
        "yes" if rerank else "no",
        str(nb_chunks),
        f"{sum(r['found'] for r in in_scope)}/{len(in_scope)}",
        f"{sum(ranks) / len(ranks):.1f}" if ranks else "-",
        f"{sum(distances) / len(distances):.3f}" if distances else "-",
        f"{sum(r['rejected'] for r in out_scope)}/{len(out_scope)}",
        f"{sum(r['sent'] for r in rows) / len(rows):.1f}",
    ]
    if use_llm:
        cells.append(f"{sum(r['correct'] for r in rows)}/{len(rows)}")
    return "| " + " | ".join(cells) + " |"


def main():
    use_llm = "--no-llm" not in sys.argv
    with open("eval_questions.json", encoding="utf-8") as f:
        questions = json.load(f)

    header = [
        "Embedding", "chunk_size", "k / n", "Threshold", "Re-ranking", "Chunks in DB",
        "Right chunk sent", "Avg rank of right chunk", "Avg distance of right chunk",
        "Out-of-scope refused", "Avg chunks sent",
    ]
    if use_llm:
        header.append("Correct answers")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    details = []
    for config in CONFIGS:
        nb_chunks, rows = run_config(questions, *config, use_llm)
        lines.append(summary_line(config, nb_chunks, rows, use_llm))
        print(lines[-1], flush=True)
        details.append((config, rows))

    print("\n" + "\n".join(lines))
    # Le détail (avec les réponses du LLM) reste local : il cite le contenu des documents.
    with open("experiments_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
