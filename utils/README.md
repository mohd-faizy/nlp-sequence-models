# Core Utility Package (`utils/`)

This package centralizes all shared preprocessing functions, offline dataset loaders, custom neural layer primitives, metric calculators, and intelligent path resolution utilities utilized across the 13 sequential notebooks.

---

## Directory Architecture

```
utils/
├── __init__.py        # Top-level package exports & public API
├── utils.py           # Core implementation engine, path resolver & NLP helpers
├── utils_nb.py        # Backward-compatibility alias forwarding utils.py
└── README.md          # Package architecture & API reference
```

---

## Core Capabilities & API Reference

### 1. Dynamic Path Resolution (`resolve_path`)
Eliminates broken relative file paths regardless of whether code runs from repository root, subfolders, or Jupyter kernel sessions.
- Automatically normalizes legacy paths (`ner_dataset.csv`, `questions.csv`, `ner_vocab_words.txt`, etc.) to canonical `data/` subdirectories.
- Inspects root directory, parent directories, and package locations dynamically.

```python
from utils import resolve_path

csv_path = resolve_path("ner_dataset.csv")  # Resolves to: data/features/ner_dataset.csv
```

### 2. Automatic Offline NLTK Registration
- Automatically detects and prepends `data/corpora/nltk_data` to `nltk.data.path`.
- Allows instant execution of `stopwords`, `twitter_samples`, `wordnet`, and `punkt` tokenizers in fully air-gapped, offline environments without downloading external data.

### 3. Text Preprocessing & Corpus Loaders
- **`process_tweet(tweet)`**: Cleans raw Twitter strings by stripping URLs, hashtags, mentions, handles, numbers, and stopwords, returning lemmatized and stemmed token lists.
- **`load_tweets(data_dir)`**: Loads positive and negative tweet collections from offline corpora partitions into memory.
- **`get_vocab(vocab_file, tag_file)`**: Parses token-to-index vocabulary dictionaries and BIO entity mapping tables (`tag_map`) with special token handling (`<PAD>`, `<UNK>`, `O`).
- **`get_params(vocab_file, tag_file)`**: Extracts sentence sequences, token labels, and partition dimensions for NER tasks.
- **`get_dict(file_path)`**: Loads line-delimited key-value dictionaries.

### 4. Neural Architecture Primitives & Metrics
- **`Layer`**: Custom neural layer base class providing modular `__call__`, weights initialization, and forward pass abstraction for Trax/JAX networks.
- **`cosine_similarity(v1, v2)`**: Computes pairwise cosine similarity matrices across normalized sentence vectors.
- **`triplet_loss(v1, v2, margin)`**: Implements the modified triplet loss penalty for metric similarity learning and hard negative mining.
- **`compute_accuracy(preds, labels)`**: Evaluates multi-class sequence tagging accuracy masking padding tokens.

---

## Usage in Notebooks

To import utilities in any root notebook:

```python
# Direct import from package
from utils import resolve_path, process_tweet, get_vocab

# Or module-level import
import utils.utils as utils
```
