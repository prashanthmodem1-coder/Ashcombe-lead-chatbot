from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FAQVectorStore:
    """Small local vector store backed by TF-IDF.

    It keeps FAQ data in the RAG path without requiring API keys or network access.
    External embedding providers can be substituted by replacing this class in the agent.
    """

    def __init__(self, faq_rows: list[dict[str, str]]) -> None:
        self.rows = faq_rows
        corpus = [f'{row["question"]} {row["answer"]}' for row in faq_rows]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.vectors = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, threshold: float = 0.12) -> dict[str, str] | None:
        if not query.strip():
            return None
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.vectors)[0]
        index = int(scores.argmax())
        if scores[index] < threshold:
            return None
        return self.rows[index]
