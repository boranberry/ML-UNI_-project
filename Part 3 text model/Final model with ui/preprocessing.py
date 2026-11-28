import re
import html
from functools import lru_cache
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer


DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
ALEF_VARIANTS = re.compile("[أإآٱ]")

def clean_arabic_text(text):

    if not isinstance(text, str):
        return ""

    HIDDEN_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
    text = HIDDEN_CHARS.sub("", text)

    EMAIL = re.compile(
        r"\b[A-Za-z0-9._%+-]+\s*@\s*[A-Za-z0-9.-]+\s*\.\s*[A-Za-z]{2,}\b"
    )
    text = EMAIL.sub(" ", text)

    URL = re.compile(
        r"https?:\s*/\s*/\s*"
        r"|\b(?:https?://\s*)?(?:www\s*\.\s*)?(?:[a-z0-9-]+\s*\.\s*)+[a-z]{2,}(?:\s*/[^\s]*)?",
        re.IGNORECASE
    )
    text = URL.sub(" ", text)

    text = html.unescape(text)

    HTML_TAG = re.compile(r"<[^>]+>")
    text = HTML_TAG.sub(" ", text)

    text = DIACRITICS.sub("", text)

    text = text.replace("\u0640", "")

    text = ALEF_VARIANTS.sub("ا", text)

    text = text.replace("ى", "ي")

    DIGITS = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
    text = DIGITS.sub(" ", text)

    LATIN = re.compile(r"[A-Za-z]")
    text = LATIN.sub(" ", text)

    NON_ARABIC = re.compile(r"[^\u0621-\u064A\s]")
    text = NON_ARABIC.sub(" ", text)

    WHITESPACE = re.compile(r"\s+")
    text = WHITESPACE.sub(" ", text).strip()

    return text



nltk.download("stopwords", quiet=True)

STOPWORDS = pd.Series(list(stopwords.words("arabic")))

STOPWORDS = (STOPWORDS.str.replace(DIACRITICS, "", regex=True)
            .str.replace("\u0640", "", regex=False)
            .str.replace(ALEF_VARIANTS, "ا", regex=True)
            .str.replace("ى", "ي", regex=False)
            )
STOPWORDS = set(STOPWORDS)

def remove_stopwords(text):
    return " ".join(word for word in text.split() if word not in STOPWORDS)
stemmer = SnowballStemmer("arabic")



@lru_cache(maxsize=None)
def stem_word(word):
    return stemmer.stem(word)

def stem_text(text):
    return " ".join(stem_word(word) for word in text.split())
