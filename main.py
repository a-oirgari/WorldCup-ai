import argparse

from src.config import settings


def main():
    parser = argparse.ArgumentParser(description="WorldCup AI")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="indexer le PDF")
    index.add_argument("--force", action="store_true", help="tout réindexer")

    ask = commands.add_parser("ask", help="poser une question")
    ask.add_argument("question")

    commands.add_parser("chat", help="discuter en boucle")

    scores = commands.add_parser("scores", help="voir les scores de recherche")
    scores.add_argument("question")

    commands.add_parser("calibrate", help="aider à choisir le seuil de pertinence")

    evaluation = commands.add_parser("evaluate", help="évaluer avec RAGAS")
    evaluation.add_argument("--limit", type=int, help="nombre de questions à évaluer")

    args = parser.parse_args()

    if args.command in ("ask", "chat", "evaluate") and not settings.GROQ_API_KEY:
        raise SystemExit("GROQ_API_KEY est vide : remplis le fichier .env")

    # Les imports sont ici pour ne charger que ce qui est nécessaire
    if args.command == "index":
        from src.ingestion.indexing import index_documents

        index_documents(force=args.force)

    elif args.command == "scores":
        from src.retrieval.retriever import search_with_scores

        for doc, score in search_with_scores(args.question):
            meta = doc.metadata
            print(f"{score:.3f} | article {meta['article_number']} | page {meta['page']}")

    elif args.command == "calibrate":
        from src.evaluation.dataset import load_test_dataset
        from src.retrieval.retriever import search_with_scores

        # Meilleur score obtenu par chaque question du jeu de test
        for item in load_test_dataset():
            best = search_with_scores(item["question"], k=1)[0][1]
            label = "avec réponse" if item["answerable"] else "SANS réponse"
            print(f"{best:.3f} | {label} | {item['question']}")

    elif args.command == "evaluate":
        from src.evaluation.evaluator import run_evaluation

        run_evaluation(args.limit)

    else:
        from src.pipelines.rag_chain import build_rag_chain

        chain = build_rag_chain()

        def answer(question):
            result = chain.invoke(question)
            print(f"\n{result['answer']}")
            if result["sources"]:
                print("\nSources :")
                for source in result["sources"]:
                    print(f"  - {source}")
            print()

        if args.command == "ask":
            answer(args.question)
        else:
            print("Tape 'exit' pour quitter.")
            while (question := input("Question : ").strip()).lower() != "exit":
                if question:
                    answer(question)


if __name__ == "__main__":
    main()
