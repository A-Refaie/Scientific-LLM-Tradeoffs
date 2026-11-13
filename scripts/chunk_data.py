import os
import numpy as np


def _compute_boundaries(length, max_tokens, overlap):
    if max_tokens <= 5:
        raise RuntimeError("Generation length is way too long!")

    step = max_tokens - overlap
    if step <= 0:
        raise RuntimeError("overlap must be smaller than max_tokens")

    if length <= max_tokens:
        return [(0, length)]

    n_chunks = int(np.ceil((length - overlap) / step))
    starts = [i * step for i in range(n_chunks)]
    return [(start, min(start + max_tokens, length)) for start in starts]


def chunk_data(
    filename,
    tokenizer,
    max_seq_length,
    max_generation_tokens,
    overlap=64,
    output_folder=None,
):
    """
    Chunk data by max tokens and generation length.

    Args:
        filename: Path to the input file to chunk
        tokenizer: The tokenizer to use for tokenization
        max_seq_length: Maximum sequence length for the model
        max_generation_tokens: Maximum tokens for generation
        overlap: Number of tokens to overlap between chunks
        output_folder: Optional folder to save chunks (if None, saves in same directory as input)

    Returns:
        List of chunked file paths
    """
    assert filename is not None
    assert os.path.exists(filename)
    assert tokenizer is not None

    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()

    max_tokens = max_seq_length - max_generation_tokens * 2 - 128
    input_ids = tokenizer(text, add_special_tokens=False).input_ids
    length = len(input_ids)
    boundaries = _compute_boundaries(length, max_tokens, overlap)

    filename_base, extension = os.path.splitext(filename)
    if filename_base.endswith("/"):
        filename_base = filename_base[:-1]

    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)
        filename_base = os.path.join(output_folder, os.path.basename(filename_base))

    all_filenames = []
    for i, (left, right) in enumerate(boundaries):
        chunked_text = tokenizer.decode(input_ids[left:right])
        new_filename = f"{filename_base}_{i}{extension}"
        all_filenames.append(new_filename)
        with open(new_filename, "w", encoding="utf-8") as f:
            f.write(chunked_text)

    return all_filenames


def chunk_text(
    text,
    tokenizer,
    max_seq_length,
    max_generation_tokens,
    overlap=64,
):
    """
    Chunk text into smaller pieces without saving to files.

    Args:
        text: The text to chunk
        tokenizer: The tokenizer to use for tokenization
        max_seq_length: Maximum sequence length for the model
        max_generation_tokens: Maximum tokens for generation
        overlap: Number of tokens to overlap between chunks

    Returns:
        List of text chunks
    """
    max_tokens = max_seq_length - max_generation_tokens * 2 - 128
    input_ids = tokenizer(text, add_special_tokens=False).input_ids
    length = len(input_ids)
    boundaries = _compute_boundaries(length, max_tokens, overlap)

    chunks = []
    for left, right in boundaries:
        chunked_text = tokenizer.decode(input_ids[left:right])
        chunks.append(chunked_text)

    return chunks
