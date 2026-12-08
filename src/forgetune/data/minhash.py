"""Deterministic MinHash screening with exact Jaccard confirmation.

Quadratic comparisons are deliberately bounded; this implementation targets small
curation jobs rather than large distributed datasets. Similarity is heuristic.
"""
import hashlib
import re


def shingles(text: str, width: int = 3) -> set[str]:
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    if not words:
        return set()
    if len(words) < width:
        return {" ".join(words)}
    return {" ".join(words[i:i + width]) for i in range(len(words) - width + 1)}


def signature(items: set[str], permutations: int = 64) -> tuple[int, ...]:
    if not items or permutations <= 0:
        raise ValueError("nonempty shingles and a positive permutation count required")
    hashes = [int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8).digest(), "big") for item in items]
    prime = 18446744073709551557
    return tuple(min(((2 * i + 1) * x + (i * 0x9E3779B97F4A7C15)) % prime for x in hashes) for i in range(permutations))


def similar_pairs(texts, threshold: float, permutations: int = 64):
    if not 0 < threshold <= 1:
        raise ValueError("near-duplicate threshold must be in (0, 1]")
    if len(texts) > 5000:
        raise ValueError("near-duplicate screening limited to 5000 records")
    sets = [shingles(t) for t in texts]
    signatures = [signature(s, permutations) if s else None for s in sets]
    # A conservative slack reduces but does not eliminate MinHash false negatives.
    floor = max(0.0, threshold - 0.25)
    for i in range(len(texts)):
        for j in range(i):
            if signatures[i] is None or signatures[j] is None:
                continue
            estimate = sum(a == b for a, b in zip(signatures[i], signatures[j])) / permutations
            if estimate < floor:
                continue
            score = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
            if score >= threshold:
                yield j, i, score
