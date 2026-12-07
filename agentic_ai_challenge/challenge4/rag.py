from typing import Any

from .vector_store import PolicyVectorStore

RAG_SYSTEM_PROMPT = """
You are Desk, a policy assistant for an industrial supply company.
Answer ONLY using the provided policy context excerpts.
Rules:
1. Cite every factual claim with the exact chunk ID in brackets, e.g., [returns.md#1].
2. If the provided context does not contain the answer, explicitly say you do not have enough information in the company policies.
3. Never guess or invent policy rules.
""".strip()


def _format_context(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for h in hits:
        blocks.append(f"[{h['id']}] (source: {h['source']}, sim: {h['similarity']})\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def _generate_bedrock_answer(
    bedrock_client: Any,
    chat_model: str,
    messages: list[dict[str, Any]],
) -> str:
    resp = bedrock_client.converse(
        modelId=chat_model,
        messages=messages,
        system=[{"text": RAG_SYSTEM_PROMPT}],
        inferenceConfig={"maxTokens": 1024},
    )
    content_blocks = resp["output"]["message"].get("content", [])
    return "".join(blk.get("text", "") for blk in content_blocks).strip()


def answer_question(
    question: str,
    store: PolicyVectorStore,
    bedrock_client: Any,
    chat_model: str,
    top_k: int = 4,
    debug: bool = False,
) -> str:
    hits = store.query(question, top_k=top_k)
    if debug:
        print("\n[DEBUG] Retrieved Chunks:")
        for h in hits:
            print(f"  - [{h['id']}] sim={h['similarity']} | {h['text'][:100].replace(chr(10), ' ')}...")

    context = _format_context(hits)
    messages = [
        {
            "role": "user",
            "content": [{"text": f"Policy Context:\n{context}\n\nQuestion: {question}"}],
        }
    ]
    answer = _generate_bedrock_answer(bedrock_client, chat_model, messages)
    print(f"\nDesk: {answer}\n")
    return answer


def interactive_rag_chat(
    store: PolicyVectorStore,
    bedrock_client: Any,
    chat_model: str,
    top_k: int = 4,
    debug: bool = False,
) -> None:
    print("\nDesk Policy RAG Chat (AWS Bedrock). Type /exit to quit.\n")
    history: list[dict[str, Any]] = []

    while True:
        try:
            q = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q:
            continue
        if q == "/exit":
            break

        hits = store.query(q, top_k=top_k)
        if debug:
            print("\n[DEBUG] Retrieved Chunks:")
            for h in hits:
                print(f"  - [{h['id']}] sim={h['similarity']}")

        context = _format_context(hits)
        turn_messages = list(history) + [
            {
                "role": "user",
                "content": [{"text": f"Policy Context:\n{context}\n\nQuestion: {q}"}],
            }
        ]
        answer = _generate_bedrock_answer(bedrock_client, chat_model, turn_messages)
        print(f"\nDesk: {answer}\n")

        history.append({"role": "user", "content": [{"text": q}]})
        history.append({"role": "assistant", "content": [{"text": answer}]})