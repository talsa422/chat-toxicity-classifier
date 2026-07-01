"""Loads and merges the gaming-chat toxicity training data.

Real competitive-game chat (Valorant TR included) mixes English gaming
slang with Turkish insults, and toxicity ranges from banter to targeted
hate speech/threats, so three datasets are combined onto a single 0/1/2
severity scale:

- dffesalbon/dota-2-toxic-chat-data (English, Dota 2 chat, 2.5k rows)
  message/target, target already 0=non-toxic, 1=moderately, 2=highly toxic.
- Overfit-GM/turkish-toxic-language (Turkish, merged offensive + hate-speech
  corpora, 77.8k rows) text/target/is_toxic, target in {OTHER, PROFANITY,
  INSULT, RACIST, SEXIST}. RACIST/SEXIST (targeted hate speech) maps to
  highly-toxic; PROFANITY/INSULT to moderately-toxic; is_toxic=0 to
  non-toxic.
- thesofakillers/jigsaw-toxic-comment-classification-challenge (English,
  Wikipedia comments, 159.6k rows), multi-label toxic/severe_toxic/obscene/
  threat/insult/identity_hate. threat/identity_hate/severe_toxic (targeted
  hate speech, incitement, extreme toxicity) map to highly-toxic;
  toxic/obscene/insult to moderately-toxic; otherwise non-toxic. Adds a
  lot of depth specifically on the hate-speech/threat end that the two
  gaming-chat sets barely cover.

Only Dota ships with train/validation/test splits; the other two ship a
single split, so a stratified split is created locally for those.
"""

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DOTA_DATASET_ID = "dffesalbon/dota-2-toxic-chat-data"
TR_DATASET_ID = "Overfit-GM/turkish-toxic-language"
JIGSAW_DATASET_ID = "thesofakillers/jigsaw-toxic-comment-classification-challenge"

LABEL_NAMES = {0: "non-toxic", 1: "moderately-toxic", 2: "highly-toxic"}

_TR_HATE_CATEGORIES = {"RACIST", "SEXIST"}


def _stratified_split(df, label_col="target"):
    train, remainder = train_test_split(
        df, test_size=0.2, stratify=df[label_col], random_state=42
    )
    val, test = train_test_split(
        remainder, test_size=0.5, stratify=remainder[label_col], random_state=42
    )
    return train, val, test


def _load_dota_splits():
    dataset = load_dataset(DOTA_DATASET_ID)
    cols = ["message", "target"]
    return (
        dataset["train"].to_pandas()[cols],
        dataset["validation"].to_pandas()[cols],
        dataset["test"].to_pandas()[cols],
    )


def _map_turkish_label(is_toxic, target):
    if not is_toxic:
        return 0
    return 2 if target in _TR_HATE_CATEGORIES else 1


def _load_turkish_splits():
    df = load_dataset(TR_DATASET_ID)["train"].to_pandas()
    df["target"] = [
        _map_turkish_label(is_toxic, target)
        for is_toxic, target in zip(df["is_toxic"], df["target"])
    ]
    df = df.rename(columns={"text": "message"})[["message", "target"]]
    return _stratified_split(df)


def _map_jigsaw_label(row):
    if row["severe_toxic"] or row["threat"] or row["identity_hate"]:
        return 2
    if row["toxic"] or row["obscene"] or row["insult"]:
        return 1
    return 0


# Jigsaw's non-toxic Wikipedia comments outnumber every toxic class ~10:1.
# Left uncapped, they dominate TF-IDF vocabulary selection (max_features
# picks the most frequent corpus-wide terms) and crowd out gaming/Turkish
# toxic-slang terms, which hurt moderately/highly-toxic recall in practice.
# Cap non-toxic rows so Jigsaw mainly contributes its (rarer, valuable)
# toxic/hate/threat examples instead of just bulking up the easy class.
_JIGSAW_NON_TOXIC_CAP = 20000


def _load_jigsaw_splits():
    df = load_dataset(JIGSAW_DATASET_ID)["train"].to_pandas()
    df["target"] = df.apply(_map_jigsaw_label, axis=1)
    df = df.rename(columns={"comment_text": "message"})[["message", "target"]]

    non_toxic = df[df["target"] == 0].sample(n=_JIGSAW_NON_TOXIC_CAP, random_state=42)
    toxic = df[df["target"] != 0]
    df = pd.concat([non_toxic, toxic], ignore_index=True)

    return _stratified_split(df)


def load_splits():
    """Returns (train_df, val_df, test_df) pandas DataFrames with 'message' and 'target' columns."""
    dota_train, dota_val, dota_test = _load_dota_splits()
    tr_train, tr_val, tr_test = _load_turkish_splits()
    jigsaw_train, jigsaw_val, jigsaw_test = _load_jigsaw_splits()

    train_df = pd.concat([dota_train, tr_train, jigsaw_train], ignore_index=True)
    val_df = pd.concat([dota_val, tr_val, jigsaw_val], ignore_index=True)
    test_df = pd.concat([dota_test, tr_test, jigsaw_test], ignore_index=True)
    return train_df, val_df, test_df


if __name__ == "__main__":
    train_df, val_df, test_df = load_splits()
    print(f"train: {len(train_df)} rows, validation: {len(val_df)} rows, test: {len(test_df)} rows")
    print(train_df["target"].value_counts().rename(index=LABEL_NAMES))
