import json
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .schemas import OrderRequest

EXTRACTION_SYSTEM_PROMPT = """
You are a strict data extraction engine for an industrial supply company.
Extract structured data from customer emails using the record_order_request tool.

Rules:
1. Never guess or invent SKUs. Only fill `sku` if an exact SKU/part code appears in the email; otherwise set `sku` to null.
2. Convert number words into numbers for `quantity` (e.g., "a dozen" -> 12).
3. For multi-intent emails (e.g., ordering parts AND asking about an earlier shipment), set `intent` to the primary action and put all other intents in `secondary_intents`.
""".strip()


def extract_single_email(
    client: Any,
    email_id: str,
    email_text: str,
    model: str,
    max_repairs: int = 2,
) -> dict[str, Any]:
    tool_config = {
        "tools": [
            {
                "toolSpec": {
                    "name": "record_order_request",
                    "description": "Record the structured OrderRequest extracted from the customer email.",
                    "inputSchema": {"json": OrderRequest.model_json_schema()},
                }
            }
        ],
        "toolChoice": {"tool": {"name": "record_order_request"}},
    }

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [{"text": f"Extract the structured OrderRequest from this email:\n\n{email_text}"}],
        }
    ]

    total_in_tokens = 0
    total_out_tokens = 0
    start_time = time.perf_counter()
    last_error = ""
    raw_output = ""

    for attempt in range(max_repairs + 1):
        try:
            response = client.converse(
                modelId=model,
                messages=messages,
                system=[{"text": EXTRACTION_SYSTEM_PROMPT}],
                toolConfig=tool_config,
                inferenceConfig={"maxTokens": 2048},
            )

            usage = response.get("usage", {})
            total_in_tokens += usage.get("inputTokens", 0)
            total_out_tokens += usage.get("outputTokens", 0)

            assistant_msg = response["output"]["message"]
            tool_use_block = next(
                (blk["toolUse"] for blk in assistant_msg.get("content", []) if "toolUse" in blk),
                None,
            )

            if not tool_use_block:
                raise ValueError("Model did not return a toolUse block.")

            tool_use_id = tool_use_block["toolUseId"]
            raw_dict = tool_use_block["input"]
            raw_output = json.dumps(raw_dict, ensure_ascii=False)

            validated = OrderRequest.model_validate(raw_dict)
            latency = time.perf_counter() - start_time

            return {
                "email_id": email_id,
                "status": "validated",
                "attempts": attempt + 1,
                "model": model,
                "latency_sec": round(latency, 3),
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "data": validated.model_dump(),
            }

        except (ValidationError, ValueError, KeyError, Exception) as err:
            last_error = str(err)
            if attempt < max_repairs and "assistant_msg" in locals() and "tool_use_id" in locals():
                messages.append(assistant_msg)
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "toolResult": {
                                    "toolUseId": tool_use_id,
                                    "content": [
                                        {
                                            "text": (
                                                f"Your previous tool arguments failed validation with this error:\n"
                                                f"{last_error}\n\n"
                                                f"Call record_order_request again with corrected arguments that strictly satisfy the schema."
                                            )
                                        }
                                    ],
                                    "status": "error",
                                }
                            }
                        ],
                    }
                )

    latency = time.perf_counter() - start_time
    return {
        "email_id": email_id,
        "status": "needs_review",
        "attempts": max_repairs + 1,
        "model": model,
        "latency_sec": round(latency, 3),
        "input_tokens": total_in_tokens,
        "output_tokens": total_out_tokens,
        "error": last_error,
        "raw_output": raw_output,
    }


def batch_extract(
    client: Any,
    emails_dir: Path,
    results_path: Path,
    review_path: Path,
    model: str,
) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.parent.mkdir(parents=True, exist_ok=True)

    email_files = sorted(
        [p for p in emails_dir.iterdir() if p.is_file() and p.suffix in {".txt", ".eml", ".md", ".json"}]
    )

    if not email_files:
        print(f"No email files found in {emails_dir}")
        return

    validated_count = 0
    review_count = 0
    total_tokens = 0
    total_latency = 0.0

    with (
        open(results_path, "w", encoding="utf-8") as res_f,
        open(review_path, "w", encoding="utf-8") as rev_f,
    ):
        for idx, file_path in enumerate(email_files, start=1):
            text = file_path.read_text(encoding="utf-8")
            record = extract_single_email(
                client=client,
                email_id=file_path.name,
                email_text=text,
                model=model,
                max_repairs=2,
            )

            total_tokens += record["input_tokens"] + record["output_tokens"]
            total_latency += record["latency_sec"]
            res_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if record["status"] == "validated":
                validated_count += 1
                print(
                    f"[{idx}/{len(email_files)}] {file_path.name} -> VALIDATED "
                    f"(attempts: {record['attempts']}, {record['latency_sec']}s)"
                )
            else:
                review_count += 1
                rev_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[{idx}/{len(email_files)}] {file_path.name} -> NEEDS_REVIEW")

    print("\n--- Batch Summary ---")
    print(f"Model:           {model}")
    print(f"Total processed: {len(email_files)}")
    print(f"Validated:       {validated_count}")
    print(f"Needs review:    {review_count}")
    print(f"Total tokens:    {total_tokens}")
    print(f"Total time:      {total_latency:.2f}s")
    print(f"Results file:    {results_path}")
    print(f"Review file:     {review_path}")