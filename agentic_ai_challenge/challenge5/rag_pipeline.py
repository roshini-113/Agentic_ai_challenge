from typing import Any

from .retriever import HybridRetriever

RAG_SYSTEM_PROMPT = """
You are Desk, a policy and product assistant for an industrial supply company.
Answer ONLY using the provided context chunks.
Rules:
1. Cite every factual claim with the exact chunk citation in brackets, e.g., [bulk_discounts.md#1].
2. When multiple policy versions exist, prioritize the passage with the most recent effective date.
3. If the context does not contain the answer, state clearly that you do not have enough information.
""".strip()


def _converse_text(
    bedrock_client: Any,
    model_id: str,
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 1024,
) -> str:
    kwargs: dict[str, Any] = {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "inferenceConfig": {"maxTokens": max_tokens},
    }
    if system_prompt:
        kwargs["system"] = [{"text": system_prompt}]

    resp = bedrock_client.converse(**kwargs)
    blocks = resp["output"]["message"].get("content", [])
    return "".join(blk.get("text", "") for blk in blocks).strip()


def _rewrite_query(
    bedrock_client: Any,
    chat_model: str,
    question: str,
    history: list[dict[str, str]],
) -> str:
    if not history:
        return question
    recent = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-4:])
    prompt = (
        "Rewrite the follow-up user question into a standalone search query using the conversation context. "
        "Return ONLY the rewritten search query.\n\n"
        f"Conversation:\n{recent}\n\nFollow-up question: {question}"
    )
    rewritten = _converse_text(bedrock_client, chat_model, prompt, max_tokens=128)
    return rewritten or question


def run_rag_turn(
    question: str,
    retriever: HybridRetriever,
    bedrock_client: Any,
    chat_model: str,
    history: list[dict[str, str]] | None = None,
    use_rewrite: bool = False,
    use_hybrid: bool = True,
    use_rerank: bool = True,
    top_k: int = 5,
    debug: bool = False,
) -> dict[str, Any]:
    search_query = (
        _rewrite_query(bedrock_client, chat_model, question, history)
        if (use_rewrite and history)
        else question
    )

    hits = retriever.search(
        query=search_query,
        top_k=top_k,
        use_hybrid=use_hybrid,
        use_rerank=use_rerank,
    )

    if debug:
        print(f"\n[DEBUG] Search Query: {search_query}")
        for h in hits:
            print(
                f"  - {h['citation']} (date={h['effective_date']}, score={h.get('final_rank_score', h['score'])}) "
                f"| {h['text'][:100].replace(chr(10), ' ')}..."
            )

    context_blocks = [
        f"{h['citation']} (effective_date: {h['effective_date']}, section: {h['section']})\n{h['text']}"
        for h in hits
    ]
    context_str = "\n\n---\n\n".join(context_blocks) if context_blocks else "No relevant documents found."

    prompt = f"Context:\n{context_str}\n\nQuestion: {question}"
    answer = _converse_text(
        bedrock_client=bedrock_client,
        model_id=chat_model,
        prompt=prompt,
        system_prompt=RAG_SYSTEM_PROMPT,
        max_tokens=1024,
    )

    return {
        "question": question,
        "search_query": search_query,
        "hits": hits,
        "answer": answer,
    }