"""Text cleaning for gaming chat messages.

Keeps things simple on purpose: TF-IDF works on word statistics, so we only
need to strip noise (URLs, repeated characters) without destroying gaming
slang/abbreviations (gg, ez, noob, afk, ...) that carry sentiment signal.
"""

import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_WORD_RE = re.compile(r"[^a-z0-9çğıöşü\s!?']")
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
WHITESPACE_RE = re.compile(r"\s+")

# str.lower() mishandles Turkish I/İ (e.g. "İSTANBUL".lower() -> "i̇stanbul"),
# so map Turkish uppercase letters explicitly before the generic lowercase pass.
_TR_UPPER_TO_LOWER = str.maketrans("İIÇĞÖŞÜ", "iıçğöşü")

# Players dodge toxicity filters by spelling slurs with digits/symbols
# ("s1ktir", "g4vat") or by inserting separators between every letter
# ("s.i.k.t.i.r", "a m k"). Both tricks are undone below so the classifier
# sees a normalized form alongside the original text.
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# Many Turkish players type without Turkish keyboard characters at all
# ("piç" -> "pic", "göt" -> "got"), including in slurs. Same trick as
# leetspeak: add the deaccented form alongside the original so the model
# learns the association from training data that already contains both
# spellings, rather than only ever seeing the accented form.
_TR_DEACCENT_MAP = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"})

SPACED_LETTERS_RE = re.compile(r"\b(?:[a-z0-9çğıöşü][ .\-_]){2,}[a-z0-9çğıöşü]\b")


def _collapse_spaced_letters(text: str) -> str:
    return SPACED_LETTERS_RE.sub(lambda m: re.sub(r"[ .\-_]", "", m.group(0)), text)


def clean_text(text: str) -> str:
    text = text.translate(_TR_UPPER_TO_LOWER).lower()
    text = URL_RE.sub(" ", text)
    text = _collapse_spaced_letters(text)  # "s.i.k.t.i.r" / "a m k" -> "siktir" / "amk"
    text = REPEATED_CHAR_RE.sub(r"\1\1", text)  # "sooooo" -> "soo"

    variants = [text]
    for mapping in (_LEET_MAP, _TR_DEACCENT_MAP):
        variant = text.translate(mapping)
        if variant not in variants:
            variants.append(variant)
    text = " ".join(variants)  # e.g. "g4vat" -> "g4vat gavat", "göt" -> "göt got"

    text = NON_WORD_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def clean_series(series):
    return series.astype(str).map(clean_text)
