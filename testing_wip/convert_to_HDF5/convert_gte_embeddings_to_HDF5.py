# Import necessary libraries
import os
from typing import List, Tuple

import h5py
import numpy as np
import torch

from app.models import ModelManager


def save_vocab_to_HDF5(
    vocab_tokens: List[str],
    vocab_embeddings: torch.Tensor,
    hdf5_path: str,
    parent_group_name: str = "gte_embeddings",
    compression: str = "gzip",
    chunk_size: Tuple[int, int] = (1000, 300),
):
    """Saves all vocabulary tokens and embeddings to an HDF5 file under a single parent.

    Args:
        vocab_tokens (List[str]): List of vocabulary tokens.
        vocab_embeddings (torch.Tensor): Tensor of vocabulary embeddings.
        hdf5_path (str): Path to the HDF5 file.
        parent_group_name (str): Name of the parent group in HDF5.
        compression (str): Compression algorithm for HDF5 datasets.
        chunk_size (Tuple[int, int]): Chunk size for the embeddings dataset.
    """
    os.makedirs(os.path.dirname(hdf5_path), exist_ok=True)

    print(f"Saving all embeddings to '{hdf5_path}' under group '{parent_group_name}'.")

    with h5py.File(hdf5_path, "a") as h5f:  # 'a' mode to append or create
        # Check if the parent group exists; if so, delete it to recreate
        if parent_group_name in h5f:
            print(f"Group '{parent_group_name}' already exists. Deleting it to recreate.")
            del h5f[parent_group_name]

        # Create the parent group
        parent_group = h5f.create_group(parent_group_name)
        print(f"Created parent group '{parent_group_name}'.")

        print("Processing all embeddings...")

        # Convert tokens to NumPy array with appropriate dtype
        tokens_np = np.array(vocab_tokens, dtype=h5py.string_dtype(encoding="utf-8"))
        embeddings_np = vocab_embeddings.cpu().numpy().astype(np.float32)

        # Save tokens dataset
        parent_group.create_dataset(
            "tokens",
            data=tokens_np,
            compression=compression,
            compression_opts=4,
            chunks=True,  # Enables chunking which is beneficial for large datasets
        )
        print(f"Saved 'tokens' dataset with compression '{compression}'.")

        # Save embeddings dataset
        parent_group.create_dataset(
            "embeddings",
            data=embeddings_np,
            compression=compression,
            compression_opts=4,
            chunks=chunk_size,
        )
        print(f"Saved 'embeddings' dataset with compression '{compression}'.")

    print(f"\nAll vocabulary embeddings saved to '{hdf5_path}' " f"under group '{parent_group_name}'.")


def compute_vocabulary_embeddings(tokenizer, embedder) -> Tuple[List[str], torch.Tensor]:
    """Computes embeddings for the entire vocabulary.

    Args:
        tokenizer: Tokenizer instance.
        embedder: Embedder instance.

    Returns:
        Tuple[List[str], torch.Tensor]: List of tokens and their corresponding embeddings.
    """
    vocab = tokenizer.get_vocab()
    tokens = list(vocab.keys())
    embeddings = embedder.encode(tokens, return_dense=True)["dense_embeddings"]

    return tokens, embeddings


def remove_duplicates_and_strip_special_chars(
    tokens: List[str], embeddings: torch.Tensor
) -> Tuple[List[str], torch.Tensor]:
    """Removes duplicate tokens from the vocabulary and strips leading underscores.

    Duplicates are defined as tokens that are identical except for leading underscores
    or '▁' characters
    (e.g., "_tecnica" and "tecnica", "▁tech" and "tech"). This function retains the token
    without the leading
    underscores or '▁'. For tokens without duplicates but with leading underscores or '▁',
     the characters
    are removed.

    Args:
        tokens (List[str]): List of vocabulary tokens.
        embeddings (torch.Tensor): Tensor of vocabulary embeddings.

    Returns:
        Tuple[List[str], torch.Tensor]: Filtered list of tokens without leading
        underscores or '▁'
        and their corresponding embeddings.
    """
    token_map = {}
    for idx, token in enumerate(tokens):
        # Define base_token by stripping leading '_' and '▁'
        base_token = token.lstrip("_▁")
        if base_token not in token_map:
            token_map[base_token] = idx
        else:
            existing_idx = token_map[base_token]
            existing_token = tokens[existing_idx]
            # Prefer token without leading '_' and '▁'
            if (not token.startswith("_") and not token.startswith("▁")) and (
                existing_token.startswith("_") or existing_token.startswith("▁")
            ):
                token_map[base_token] = idx

    # Extract the unique tokens and their corresponding embeddings
    unique_indices = sorted(token_map.values())
    unique_tokens = [tokens[i].lstrip("_▁") for i in unique_indices]
    unique_embeddings = embeddings[unique_indices]

    return unique_tokens, unique_embeddings


# Initialize ModelManager and embedder
model_manager = ModelManager()
embedder = model_manager.get_transformer_model()
tokenizer = model_manager.get_tokenizer()

# Compute vocabulary embeddings
print("Computing vocabulary embeddings...")
vocab_tokens, vocab_embeddings = compute_vocabulary_embeddings(tokenizer, embedder)
print(f"Computed embeddings for {len(vocab_tokens)} tokens.")

# Remove duplicates and strip leading underscores and '▁' from all tokens
print("Removing duplicate tokens and stripping leading underscores and '▁' characters...")
vocab_tokens, vocab_embeddings = remove_duplicates_and_strip_special_chars(vocab_tokens, vocab_embeddings)
print(f"Vocabulary size after processing: {len(vocab_tokens)} tokens.")

# Optional: Verify uniqueness
unique_tokens_set = set(vocab_tokens)
if len(unique_tokens_set) != len(vocab_tokens):
    print("Warning: There are still duplicate tokens after processing.")
else:
    print("All tokens are unique after processing.")

# Save all embeddings to HDF5 without language filtering
hdf5_path = "saved_embeddings/embeddings.h5"
print("Saving all embeddings to HDF5...")
save_vocab_to_HDF5(
    vocab_tokens,
    vocab_embeddings,
    hdf5_path,
    parent_group_name="gte_embeddings",
    compression="gzip",  # You can change or set to None if no compression is desired
    chunk_size=(1000, 300),
)
print("All embeddings saved successfully.")
