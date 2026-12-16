"""Measure cited sources and refusals through the local chat API."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def api_answer(url):
    client = build_opener(ProxyHandler({}))

    def answer(question):
        request = Request(url.rstrip("/") + "/api/chat",
                          data=json.dumps({"message": question}).encode(),
                          headers={"Content-Type": "application/json"})
        with client.open(request, timeout=600) as response:
            return json.load(response)

    return answer


def local_answer(mode):
    os.environ["RAG_MODE"] = mode
    from web.backend import rag
    print(f"Режим {mode}. Проиндексировано фрагментов: {rag.initialize()}.", flush=True)
    return rag.answer_question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--url", help="Адрес шлюза, по умолчанию GATEWAY_URL из конфигурации")
    source.add_argument("--local-mode", choices=["articles", "chunks"],
                        help="Запустить выбранный вариант RAG напрямую, не переключая шлюз")
    parser.add_argument("--output", type=Path, help="Сохранить ответы и источники в JSON")
    args = parser.parse_args()
    questions = json.loads(Path(__file__).with_name("questions.json").read_text())
    if args.local_mode:
        answer = local_answer(args.local_mode)
    else:
        from web.backend.config import GATEWAY
        answer = api_answer(args.url or GATEWAY)
    results = []
    for item in questions:
        start = perf_counter()
        result = answer(item["question"])
        sources = [f'{s["articleId"]}#{s["chunk"]}' for s in result["sources"]]
        results.append({**item, "actual": result, "seconds": round(perf_counter()-start, 2)})
        print(f'{item["id"]}. {item["question"]}\n{result["answer"]}\n'
              f'Источники: {sources}. Эталон: {item["article"]}.\n'
              f'Ожидаемый смысл: {item["expected"]}\n', flush=True)
    positives = [r for r in results if r["article"] is not None]
    negatives = [r for r in results if r["article"] is None]
    hits = sum(any(s["articleId"] == r["article"] for s in r["actual"]["sources"]) for r in positives)
    refusals = sum(not r["actual"]["sources"] and r["actual"]["answer"] == r["expected"] for r in negatives)
    print(f"Эталонный источник: {hits}/{len(positives)}. Верные отказы: {refusals}/{len(negatives)}.")
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
