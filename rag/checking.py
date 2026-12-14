from embeddings import get_embedder

samples = {
    "english": "The contract expires on December 31, 2026",
    "uzbek": "Shartnoma 2026-yil 31-dekabrda tugaydi",
    "russian": "Срок действия договора истекает 31 декабря 2026 года.",
}


def show_top_tokens(embedder, text, top_n):
    output = embedder.encode(
        [text], return_dense=False, return_sparse=True, return_colbert_vecs=False
    )

    weights = output["lexical_weights"][0]
    ranked = sorted(weights.items(), key=lambda pair: pair[1], reverse=True)[:top_n]
    print(f"\nText: {text}")
    print(f"{'token':<20}{'weight':<10}")
    print("-" * 30)

    for token_id, weight in ranked:
        token_str = embedder.tokenizer.convert_ids_to_tokens([int(token_id)])[0]
        print(f"{token_str:<20}{weight:<10.4f}")


if __name__ == "__main__":
    embedder = get_embedder()
    for language, text in samples.items():
        print(f"\n=== {language.upper()} ===")
        show_top_tokens(embedder, text, 10)
