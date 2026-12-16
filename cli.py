"""Command-line interface for querying the ISL RAG assistant."""

from __future__ import annotations

import argparse

from src.rag_engine import ISLRagEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the ISL RAG AI Assistant.")
    parser.add_argument("question", nargs="?", help="Question to ask the RAG assistant.")
    parser.add_argument("--sign", default=None, help="Optional recognized sign name.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of documents to retrieve.")
    parser.add_argument(
        "--csv",
        default="data/isl_knowledge.csv",
        help="Path to the ISL knowledge CSV file.",
    )
    args = parser.parse_args()

    engine = ISLRagEngine(knowledge_csv=args.csv, load_generator=True)

    if args.question:
        answer, sources = engine.rag_answer(
            question=args.question,
            predicted_sign=args.sign,
            top_k=args.top_k,
        )
        print("Answer:", answer)
        print("\nRetrieved sources:\n" + sources)
        return

    print("ISL RAG Assistant (interactive mode). Type 'exit' or 'quit' to stop.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        answer, sources = engine.rag_answer(question=q, predicted_sign=args.sign, top_k=args.top_k)
        print("\nAnswer:", answer)
        print("\nRetrieved sources:\n" + sources)


if __name__ == "__main__":
    main()
