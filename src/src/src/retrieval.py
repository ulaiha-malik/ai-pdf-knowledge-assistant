from sklearn.metrics.pairwise import cosine_similarity


def retrieve(
    question,
    chunks,
    chunk_embeddings,
    model,
    top_k=3
):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        question_embedding,
        chunk_embeddings
    )[0]

    ranked_indices = similarities.argsort()[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        results.append({
            "chunk": chunks[index],
            "score": float(similarities[index]),
            "index": int(index)
        })

    return results