"""Measure retrieval (offline) and, with --full, complete answers (needs MISTRAL_API_KEY).

    python -m evals.run
    python -m evals.run --full
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

from copilot.deals import make_deals
from copilot.knowledge import SearchIndex, load_sections

HERE = Path(__file__).parent


def true_kpis() -> dict[str, float]:
    """The right numbers, calculated here without any model."""
    deals = make_deals()
    won = [d for d in deals if d["stage"] == "won"]

    def win_rate(rows):
        closed = [d for d in rows if d["stage"] != "open"]
        return 100 * sum(d["stage"] == "won" for d in closed) / len(closed)
    return {"won_deals": len(won), "win_rate": win_rate(deals),
            "revenue": sum(d["amount_eur"] for d in won),
            "enterprise_win_rate": win_rate([d for d in deals if d["segment"] == "Enterprise"]),
            "avg_discount_won": sum(d["discount_pct"] for d in won) / len(won)}


def has_number(text: str, expected: float, tolerance: float = 0.01) -> bool:
    """True if the text holds the expected number, within 1 percent."""
    text = re.sub(r"(?<=\d)[,\s\u00a0\u202f](?=\d{3}(?!\d))", "", text)
    return any(abs(float(n) - expected) <= tolerance * abs(expected)
               for n in re.findall(r"\d+(?:\.\d+)?", text))


def check(case: dict, result: dict, kpis: dict) -> bool:
    text = result["answer"].lower()
    right = (has_number(text, kpis[case["kpi"]]) if "kpi" in case
             else all(re.search(pattern, text) for pattern in case["contains"]))
    used_analyst = any(s["agent"] == "kpi_analyst" for s in result["steps"])
    return result["ok"] and right and used_analyst == (case["agent"] == "kpi_analyst")


def run_retrieval(cases: list[dict]) -> None:
    index = SearchIndex(load_sections())
    top1 = top3 = 0
    for case in cases:
        found = [hit["title"] for hit in index.search(case["question"])]
        top1 += found[:1] == [case["section"]]
        top3 += case["section"] in found
        if case["section"] not in found:
            print(f"  missed: {case['question']} -> {found}")
    print(f"Retrieval: right section first {top1}/{len(cases)}, in the top 3 {top3}/{len(cases)}")


async def run_full(cases: list[dict]) -> None:
    from copilot.team import answer
    kpis, passed = true_kpis(), 0
    for case in cases:
        result = await answer(case["question"])
        ok = check(case, result, kpis)
        passed += ok
        print(f"  {'pass' if ok else 'FAIL'}  {result['seconds']:5.1f}s  {case['question']}")
    print(f"Full answers: {passed}/{len(cases)} correct and routed to the right agent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    questions = json.loads((HERE / "questions.json").read_text())
    run_retrieval(questions["retrieval"])
    if args.full:
        asyncio.run(run_full(questions["end_to_end"]))
