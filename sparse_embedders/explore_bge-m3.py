from FlagEmbedding import BGEM3FlagModel, FlagReranker
from linetimer import CodeTimer

model = BGEM3FlagModel(
    "BAAI/bge-m3", use_fp16=False
)  # Setting use_fp16 to True speeds up computation with a slight performance degradation

documents = [
    "You should stay, study and sprint.",
    "History can only prepare us to be surprised yet again.",
    "The quick brown fox jumps over the lazy dog.",
    "My bank where I keep my money is on the river bank",
]

query = "Where is the bank?"


with CodeTimer("Encoding Sentences"):
    output = model.encode(
        documents,
        batch_size=12,
        max_length=8192,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

# you can see the weight for each token:
print(model.convert_id_to_token(output["lexical_weights"]))

reranker = FlagReranker(
    "BAAI/bge-reranker-v2-m3", use_fp16=False
)  # Setting use_fp16 to True speeds up computation with a slight performance degradation

# You can map the scores into 0-1 by set "normalize=True",
# which will apply sigmoid function to the score
pairs = [[query, s] for s in documents]
with CodeTimer("Reranking Sentences"):
    score = reranker.compute_score(pairs, normalize=True)
print(score)
