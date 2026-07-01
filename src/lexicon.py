"""Fuzzy-matched safety net for very short or typo'd/obfuscated toxic words.

TF-IDF structurally can't learn much from a standalone 2-3 character
message ("oc") or a slur missing/swapping a letter ("iktir", "aslak") -
there just aren't enough characters for the statistics to work with. This
is not a general slur database: it only covers root words the classifier
already knows well in their normal spelling, so it can catch unusual
spellings of those same roots via edit distance. It only ever escalates a
prediction (never downgrades), so the classifier stays the primary signal.
"""

from preprocess import _LEET_MAP, _TR_DEACCENT_MAP, _TR_UPPER_TO_LOWER

# Root -> severity (1=moderately-toxic, 2=highly-toxic), stored already
# folded (lowercased, deaccented) since matching compares folded forms.
_ROOT_LABELS = {
    "oc": 1,
    "amk": 1,
    "pic": 1,
    "got": 1,
    "siktir": 1,
    "salak": 1,
    "aptal": 1,
    "orospu": 1,
    "gavat": 1,
    "yavsak": 1,
    "serefsiz": 1,
    "pezevenk": 1,
    "kaltak": 1,
    "ibne": 2,
}


def _fold(text: str) -> str:
    text = text.translate(_TR_UPPER_TO_LOWER).lower()
    text = text.translate(_LEET_MAP)
    text = text.translate(_TR_DEACCENT_MAP)
    return text


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _max_distance(root_len: int) -> int:
    if root_len <= 3:
        return 0  # too short to fuzzy-match without false positives
    if root_len <= 5:
        return 1
    return 2


def lexicon_severity(message: str):
    """Returns the highest-severity root match (1 or 2) found in the message, or None."""
    best = None
    for token in _fold(message).split():
        token = "".join(ch for ch in token if ch.isalnum())
        if not token:
            continue
        for root, severity in _ROOT_LABELS.items():
            if best is not None and severity <= best:
                continue
            max_dist = _max_distance(len(root))
            if abs(len(token) - len(root)) > max_dist:
                continue
            if _edit_distance(token, root) <= max_dist:
                best = severity
    return best
