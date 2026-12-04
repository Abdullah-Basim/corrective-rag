"""
Query rewriting for the correction loop. CRAG's own paper rewrites a query into
search-engine-style keywords before a web search fallback. This implementation has no web
search to fall back to (the assignment's document collection is closed), so "correction"
means: strip filler words down to the bare keywords, then re-retrieve with a wider k, which
recovers documents that a longer natural-language question's phrasing scored too low to
surface the first time.
"""

import re

_STOPWORDS = {"what", "is", "a", "an", "the", "how", "does", "do", "of", "in", "to", "for", "and", "are", "i", "can", "you", "tell", "me", "about"}


def rewrite_query(query: str) -> str:
    words = re.findall(r"[a-zA-Z]{2,}", query.lower())
    keywords = [w for w in words if w not in _STOPWORDS]
    return " ".join(keywords) if keywords else query
