# BM25 Tokenizer Class
from rank_bm25 import BM25Okapi


class BM25Tokenizer:
    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.token2id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id2token = {idx: token for idx, token in enumerate(self.vocab)}
        self.vocab_size = len(self.vocab)

    def get_vocab(self):
        return self.token2id

    def decode(self, token_ids, clean_up_tokenization_spaces=True):
        tokens = [self.id2token.get(token_id, f"ID_{token_id}") for token_id in token_ids]
        return " ".join(tokens)

    @property
    def unk_token(self):
        return "[UNK]"


# BM25 Initializer
def bm25_initializer(model_name, tokenized_corpus):
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25


# BM25 Embedding Function
def bm25_embed_function(model, documents):
    embeddings = []
    for doc in documents:
        doc_tokens = doc.split()
        # Get scores for all documents in the corpus
        # Since BM25 doesn't provide term-level scores, use IDF values
        indices = []
        values = []
        for token in set(doc_tokens):
            if token in model.idf:
                indices.append(token)
                values.append(model.idf[token])
        embeddings.append({"indices": indices, "values": values})
    return embeddings


# BM25 Extract Embeddings Function
def bm25_extract_embeddings(embeddings):
    # Embeddings are already in the desired format
    return embeddings
