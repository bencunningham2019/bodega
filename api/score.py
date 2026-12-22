import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re


def norm(s: str) -> str:
    cleaned = re.sub(r"[-_]+", " ", s.lower())
    return " ".join(cleaned.split())


def label(item: dict) -> str:
    brand = norm(str(item.get("brand") or ""))
    product = norm(str(item.get("product_name") or ""))
    variant = norm(str(item.get("variant") or ""))

    parts = [p for p in [brand] if p]
    if product and product != brand:
        parts.append(product)
    if variant and variant != product and variant != brand:
        parts.append(variant)
    return " ".join(parts)


def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def score(
    truth: list[dict],
    predicted: list[dict],
    threshold: float = 0.75,
) -> dict:
    truth_labels = [label(item) for item in truth]
    pred_labels = [label(item) for item in predicted]

    candidates: list[tuple[float, int, int]] = []
    for t_idx, t_lbl in enumerate(truth_labels):
        for p_idx, p_lbl in enumerate(pred_labels):
            ratio = sim(t_lbl, p_lbl)
            if ratio >= threshold:
                candidates.append((ratio, t_idx, p_idx))

    candidates.sort(key=lambda x: x[0], reverse=True)

    used_truth: set[int] = set()
    used_pred: set[int] = set()
    matched: list[tuple[str, str, float]] = []

    for ratio, t_idx, p_idx in candidates:
        if t_idx in used_truth or p_idx in used_pred:
            continue
        used_truth.add(t_idx)
        used_pred.add(p_idx)
        matched.append((truth_labels[t_idx], pred_labels[p_idx], ratio))

    missed = [
        truth_labels[i] for i in range(len(truth_labels)) if i not in used_truth
    ]
    hallucinated = [
        pred_labels[i] for i in range(len(pred_labels)) if i not in used_pred
    ]

    precision = len(matched) / len(pred_labels) if pred_labels else 0.0
    recall = len(matched) / len(truth_labels) if truth_labels else 0.0

    return {
        "matched": matched,
        "missed": missed,
        "hallucinated": hallucinated,
        "precision": precision,
        "recall": recall,
    }


def _load_beverages(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("beverages"), list):
        return data["beverages"]
    raise ValueError(f"{path} must be a JSON list or an object with a 'beverages' list")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score a Grok vision ShelfScan JSON against ground truth."
    )
    parser.add_argument(
        "truth_path",
        nargs="?",
        default="eval/ground_truth.json",
        help="Path to ground truth JSON (default: eval/ground_truth.json)",
    )
    parser.add_argument(
        "pred_path",
        nargs="?",
        default="artifacts/last_scan.json",
        help="Path to predicted scan JSON (default: artifacts/last_scan.json)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Minimum SequenceMatcher similarity ratio to count as a match (default: 0.75)",
    )
    args = parser.parse_args()

    truth = _load_beverages(args.truth_path)
    predicted = _load_beverages(args.pred_path)
    result = score(truth, predicted, threshold=args.threshold)

    print(
        f"Matched: {len(result['matched'])} | "
        f"Missed: {len(result['missed'])} | "
        f"Hallucinated: {len(result['hallucinated'])}"
    )
    print(
        f"Precision: {result['precision'] * 100:.1f}% | "
        f"Recall: {result['recall'] * 100:.1f}%"
    )

    if result["matched"]:
        print("\nMatched:")
        for t_lbl, p_lbl, ratio in result["matched"]:
            print(f"  [{ratio:.2f}] {t_lbl}  <->  {p_lbl}")

    if result["missed"]:
        print("\nMissed:")
        for lbl in result["missed"]:
            print(f"  - {lbl}")

    if result["hallucinated"]:
        print("\nHallucinated:")
        for lbl in result["hallucinated"]:
            print(f"  - {lbl}")


if __name__ == "__main__":
    main()
