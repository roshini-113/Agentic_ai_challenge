import csv
import json
from pathlib import Path
from typing import Any


def generate_label_template(results_path: Path, labels_path: Path, count: int = 15) -> None:
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    if labels_path.exists():
        print(f"{labels_path} already exists. Delete or rename it first so manual labels aren't overwritten.")
        return

    records = []
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["status"] == "validated":
                records.append({"email_id": row["email_id"], "expected": row["data"]})
            if len(records) >= count:
                break

    with open(labels_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Created labeling template with {len(records)} emails -> {labels_path}")
    print("Open the corresponding emails in agentic_ai_challenge/data/emails/ and correct 'expected' values.")


def print_accuracy_report(results_path: Path, labels_path: Path) -> None:
    if not labels_path.exists():
        print(f"Ground truth file not found at {labels_path}. Run 'init-labels' first.")
        return

    predictions = {}
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            predictions[row["email_id"]] = row

    fields = ["customer", "intent", "secondary_intents", "requested_date", "urgency", "line_items"]
    correct = {field: 0 for field in fields}
    total = 0

    def norm(val: Any) -> Any:
        return val.strip().lower() if isinstance(val, str) else val

    def norm_items(items: list[dict]) -> list[tuple]:
        out = []
        for it in items:
            out.append((
                norm(it.get("sku") or ""),
                norm(it.get("description") or ""),
                float(it.get("quantity", 0)),
                norm(it.get("unit") or ""),
            ))
        return sorted(out)

    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            gt_row = json.loads(line)
            eid = gt_row["email_id"]
            expected = gt_row["expected"]
            pred_row = predictions.get(eid)

            total += 1
            if not pred_row or pred_row.get("status") != "validated":
                continue

            actual = pred_row["data"]

            for field in ["customer", "intent", "requested_date", "urgency"]:
                if norm(actual.get(field)) == norm(expected.get(field)):
                    correct[field] += 1

            if sorted(actual.get("secondary_intents", [])) == sorted(expected.get("secondary_intents", [])):
                correct["secondary_intents"] += 1

            if norm_items(actual.get("line_items", [])) == norm_items(expected.get("line_items", [])):
                correct["line_items"] += 1

    if total == 0:
        print("No labeled emails found.")
        return

    print(f"\n=== Field-Level Accuracy ({total} Labeled Emails) ===")
    total_hits = 0
    for field in fields:
        acc = (correct[field] / total) * 100
        total_hits += correct[field]
        print(f"{field:<20}: {correct[field]:>2}/{total} ({acc:5.1f}%)")

    overall = (total_hits / (total * len(fields))) * 100
    print("-" * 42)
    print(f"{'Overall Field Acc':<20}: {overall:5.1f}%")


def audit_skus_against_catalog(results_path: Path, catalog_path: Path) -> None:
    valid_skus = set()
    with open(catalog_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sku_val = row.get("sku") or row.get("SKU") or next(iter(row.values()))
            if sku_val:
                valid_skus.add(sku_val.strip().upper())

    hallucinated = []
    populated_count = 0

    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("status") != "validated":
                continue
            for item in row["data"].get("line_items", []):
                sku = item.get("sku")
                if sku:
                    populated_count += 1
                    if sku.strip().upper() not in valid_skus:
                        hallucinated.append((row["email_id"], sku, item.get("description")))

    print("\n=== Catalog SKU Audit (Break It) ===")
    print(f"Total SKUs populated by model : {populated_count}")
    print(f"Non-existent in catalog.csv   : {len(hallucinated)}")
    for eid, sku, desc in hallucinated:
        print(f"  - {eid}: SKU='{sku}' | Description='{desc}'")