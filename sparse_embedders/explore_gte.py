# You can find the script gte_embedding.py in
# https://huggingface.co/Alibaba-NLP/gte-multilingual-base/blob/main/scripts/gte_embedding.py
import torch
from linetimer import CodeTimer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sparse_embedders.gte_embedding_original import GTEEmbeddingOriginal

model_name_or_path = "Alibaba-NLP/gte-multilingual-base"
embedder = GTEEmbeddingOriginal(model_name_or_path)

documents = [
    "Hello, how are you?",
    "Ciao, come stai?",
    "Break a leg!",
    "In bocca al lupo!",
    "Apple is a major tech company.",
    "Apple è una grande azienda tecnologica.",
]

query = "Viel Glück"
with CodeTimer("Encoding Sentences"):
    embs = embedder.encode(documents, return_dense=True, return_sparse=True)
print("dense_embeddings vecs", embs["dense_embeddings"])
print("token_weights", embs["token_weights"])


model_name_or_path = "Alibaba-NLP/gte-multilingual-reranker-base"

tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
reranker = AutoModelForSequenceClassification.from_pretrained(
    model_name_or_path, trust_remote_code=True, torch_dtype=torch.float16
)
reranker.eval()
pairs = [(query, doc) for doc in documents]

with CodeTimer("Reranking Sentences"):
    with torch.no_grad():
        inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
        scores = (
            reranker(**inputs, return_dict=True)
            .logits.view(
                -1,
            )
            .float()
        )
print(scores)

# build reverse vocabulary
reverse_vocab = {v: k for k, v in tokenizer.vocab.items()}

# check ids of translated tokens
print(tokenizer.encode("Hello", add_special_tokens=False)[0])
print(tokenizer.encode("Ciao", add_special_tokens=False)[0])
