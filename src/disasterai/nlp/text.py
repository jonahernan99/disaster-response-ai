"""Tweet normalization, and a check that no test tweet is a near-copy of a training tweet.

Tweets repeat with small changes: a retweet adds "RT @someone:", a copy carries another
shortened link. If such copies sit on both sides of a split, a model is rewarded for
remembering them. ``duplicate_key`` reduces a tweet to its words so they can be found.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

URL = re.compile(r"https?://\S+|www\.\S+")
USER = re.compile(r"@\w+")
RETWEET = re.compile(r"^rt\b:?")
NOT_WORD = re.compile(r"[^\w#]+")
SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lower case, HTML entities decoded, links and user names replaced by placeholders,
    a leading retweet marker dropped. Hashtags keep their word (#flood also gives flood)."""
    text = html.unescape(text).lower()
    text = URL.sub(" httpurl ", text)
    text = USER.sub(" atuser ", text)
    text = RETWEET.sub(" ", text.strip())
    text = re.sub(r"#(\w+)", r"#\1 \1", text)
    return SPACES.sub(" ", text).strip()


def duplicate_key(text: str) -> str:
    """The words of a tweet without links, user names, retweet markers or punctuation."""
    text = html.unescape(text).lower()
    text = URL.sub(" ", text)
    text = USER.sub(" ", text)
    text = RETWEET.sub(" ", text.strip())
    return " ".join(NOT_WORD.sub(" ", text).split())


def near_duplicates(reference: Iterable[str], texts: Iterable[str]) -> int:
    """How many of ``texts`` have the same duplicate key as some reference text."""
    keys = {duplicate_key(t) for t in reference}
    return sum(1 for t in texts if duplicate_key(t) in keys)
