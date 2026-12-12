"""Golden bilingual RAG evaluation runner over the 3 workspace PDFs."""

import asyncio
import json
from pathlib import Path

from campus_mind.config import get_settings
from campus_mind.container import build_container
from campus_mind.schemas import ChatRequest


async def run_evaluation(golden_path: Path) -> None:
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your-"):
        raise SystemExit("ERROR: Set a valid OPENAI_API_KEY in .env before running evaluation.")

    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    container = build_container(settings)
    await container.startup()

    passed = 0
    try:
        for case in cases:
            req = ChatRequest(question=case["question"])
            res = await container.rag_pipeline.answer_question(req)

            route_ok = res.route.value == case["expected_route"]
            lang_ok = res.answer_language == case["expected_answer_language"]
            grounded_ok = res.grounded == case["expected_grounded"]

            cite_ok = True
            if case["expected_doc_name"]:
                cited_pairs = {(c.doc_name, c.page_number) for c in res.citations}
                cite_ok = any(
                    (case["expected_doc_name"], p) in cited_pairs for p in case["expected_pages"]
                )

            kw_ok = True
            if case["expected_keywords"]:
                lowered = res.answer.lower()
                kw_ok = any(kw.lower() in lowered for kw in case["expected_keywords"])

            ok = route_ok and lang_ok and grounded_ok and cite_ok and kw_ok
            if ok:
                passed += 1

            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {case['id']} | route={res.route.value} (exp {case['expected_route']}) | "
                f"lang={res.answer_language} | grounded={res.grounded} | "
                f"cites={[(c.doc_name, c.page_number) for c in res.citations]}"
            )
            if not ok:
                print(f"       Answer preview: {res.answer[:220]}...")

        print(f"\nEvaluation Summary: {passed}/{len(cases)} cases passed.")
    finally:
        await container.shutdown()


if __name__ == "__main__":
    asyncio.run(run_evaluation(Path("eval/golden_qa.json")))
