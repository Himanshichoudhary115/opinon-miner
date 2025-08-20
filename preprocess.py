import re
import spacy
import nltk
from nltk.corpus import stopwords

# Download stopwords if missing
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

# Load spaCy model with tagger for lemmatization, disable ner & parser
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
def preprocess_text(text: str) -> str:
    """Fast cleaning + remove stopwords."""
    text = re.sub(r"[^a-zA-Z\s]", " ", str(text))
    tokens = [w.lower() for w in text.split() if w.lower() not in stop_words and len(w) > 1]
    return " ".join(tokens)


def preprocess_dataframe_fast(df, text_column="review"):
    """Apply fast preprocessing to entire DataFrame column."""
    df["cleaned_text"] = df[text_column].apply(preprocess_text_fast)
    return df

def preprocess_dataframe_spacy(df, text_column="review", batch_size=500, n_process=1):
    """Preprocessing with spaCy lemmatization (slower, but lemmatizes)."""
    df[text_column] = df[text_column].apply(lambda x: re.sub(r"[^a-zA-Z\s]", " ", str(x)).lower().strip())
    processed_texts = []

    for doc in nlp.pipe(df[text_column], batch_size=batch_size, n_process=n_process):
        tokens = [
            token.lemma_.lower()
            for token in doc
            if token.lemma_.isalpha() and token.lemma_.lower() not in stop_words and len(token.lemma_) > 1
        ]
        processed_texts.append(" ".join(tokens))

    df["cleaned_text"] = processed_texts
    return df
