import time

from fastembed import SparseTextEmbedding
from transformers import AutoTokenizer

# Define the supported SPLADE model
model_name = "prithivida/Splade_PP_en_v1"  # SPLADE

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Example documents
documents = [
    "You should stay, study and sprint.",
    "History can only prepare us to be surprised yet again.",
    "The quick brown fox jumps over the lazy dog.",
    "My bank where I keep my money is on the river bank",
    "Technology",
]

# Initialize the SPLADE model
model = SparseTextEmbedding(model_name=model_name)


# Benchmark Function for SPLADE
print(f"\nBenchmarking Model: {model_name}")

# Measure embedding time
start_time = time.time()
embeddings = list(model.embed(documents))
end_time = time.time()
embedding_time = end_time - start_time
print(f"Time taken to compute embeddings for {len(documents)} documents: " f"{embedding_time:.4f} seconds")

# Retrieve vocabulary size
try:
    total_tokens = tokenizer.vocab_size
    print(f"Total Vocabulary Size: {total_tokens}")
except AttributeError:
    print("Unable to retrieve vocabulary size for sparsity calculation.")
    total_tokens = None

# Analyze each document's embedding
for i, embedding in enumerate(embeddings):
    print(f'\nDocument {i + 1}: "{documents[i]}"')
    if total_tokens:
        non_zero = len(embedding.indices)
        sparsity = (non_zero / total_tokens) * 100
        print(f"  Non-zero dimensions: {non_zero}")
        print(f"  Sparsity: {sparsity:.4f}%")
    else:
        print(f"  Non-zero dimensions: {len(embedding.indices)}")

    # Display expanded embedding
    sorted_values_indices = sorted(zip(embedding.values, embedding.indices), reverse=True)
    print("  Words and Values:")
    for value, index in sorted_values_indices:
        try:
            word = tokenizer.decode([index]).strip()
        except Exception:
            word = f"ID_{index}"
        print(f"    Word: {word}, Value: {value:.4f}")
print("-" * 50)
