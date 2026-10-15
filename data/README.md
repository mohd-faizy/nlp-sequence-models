# Data Catalog & Schema Reference

This directory houses all datasets, pre-trained weights, dictionaries, vocabularies, and text corpora utilized across the Natural Language Processing with Sequence Models curriculum. All assets are organized into domain-specific subdirectories with standardized `snake_case` naming conventions.

---

## Directory Overview

```
data/
├── features/          # Tabular datasets, feature matrices, and evaluation pairs (CSV)
├── embeddings/        # Pre-trained model weights, pickled checkpoints, and embeddings
├── dictionaries/      # Vocabulary lookups, tag mappings, and parameter metadata
└── corpora/           # Raw text corpora, Shakespeare works, and local NLTK offline bundles
```

---

## 1. Feature Datasets (`data/features/`)

Tabular datasets and feature matrices used for supervised sequence tagging and pairwise semantic similarity.

| File | Format | Records / Dimensions | Size | Description | Associated Notebooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ner_dataset.csv` | CSV (`ISO-8859-1`) | 1,048,575 rows × 4 columns (`Sentence #`, `Word`, `POS`, `Tag`) | 14.16 MB | GMB (Groningen Meaning Bank) corpus for Named Entity Recognition tagged with BIO entity scheme and POS tags. | `09_named_entity_recognition_lstm.ipynb` |
| `questions.csv` | CSV (`utf-8`) | 404,290 rows × 6 columns (`id`, `qid1`, `qid2`, `question1`, `question2`, `is_duplicate`) | 58.72 MB | Quora Question Pairs benchmark dataset for semantic text similarity and duplicate question detection. | `13_question_duplicates_siamese_networks.ipynb` |

### Schema Specifications

#### `ner_dataset.csv`
- `Sentence #`: Sentence identifier (e.g., `Sentence: 1`, followed by `NaN` for subsequent tokens in that sentence).
- `Word`: Tokenized lexical surface form.
- `POS`: Part-of-speech tag (Penn Treebank tagset, e.g., `NNP`, `VBZ`, `IN`).
- `Tag`: Named entity tag using IOB notation (`B-geo`, `I-geo`, `B-per`, `I-per`, `B-org`, `I-org`, `B-gpe`, `B-tim`, `O`).

#### `questions.csv`
- `id`: Unique record integer identifier.
- `qid1`: Integer ID for first question.
- `qid2`: Integer ID for second question.
- `question1`: Full text string of question 1.
- `question2`: Full text string of question 2.
- `is_duplicate`: Binary ground truth target (`1` = semantically duplicate, `0` = distinct).

---

## 2. Pre-trained Embeddings & Weights (`data/embeddings/`)

Serialized neural network weights and trained model parameter dictionaries for offline inference and evaluation.

| File | Format | Dimensions / Architecture | Size | Description | Associated Notebooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ner_model_weights.pkl.gz` | Gzip Pickled Trax Model | Embedding (35180, 50) + LSTM (50 units) + Dense (17) | 18.18 MB | Pre-trained Trax weights for bidirectional LSTM Named Entity Recognition classifier. | `09_named_entity_recognition_lstm.ipynb` |
| `siamese_model_weights.pkl.gz` | Gzip Pickled Trax Model | Siamese Twin (LSTM 128 units, L2 Norm, Embedding 41799, 128) | 22.71 MB | Pre-trained weights for Siamese question duplicate network evaluated with Modified Triplet Loss. | `13_question_duplicates_siamese_networks.ipynb` |
| `ner_checkpoint_weights.pkl.gz` | Gzip Pickled Trax Checkpoint | Embedding + LSTM + Dense | 12.12 MB | Intermediate training loop checkpoint for NER model after 100 optimization steps. | `09_named_entity_recognition_lstm.ipynb` |

---

## 3. Dictionaries & Metadata (`data/dictionaries/`)

Vocabulary lookups, token mappings, tag mappings, and dataset parameter configurations.

| File | Format | Entries / Keys | Size | Description | Associated Notebooks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ner_vocab_words.txt` | Text (1 token / line) | 35,179 words | 302.66 KB | Complete vocabulary lexicon for NER corpus. Line index corresponds to vocabulary token ID. | `09_named_entity_recognition_lstm.ipynb` |
| `ner_tags_map.txt` | Text (1 tag / line) | 17 entity tags | 98 B | Complete target label mapping for Named Entity Recognition (`O`, `B-geo`, `B-gpe`, `B-per`, etc.). | `09_named_entity_recognition_lstm.ipynb` |
| `ner_dataset_params.json` | JSON | 4 keys | 313 B | Metadata configuration detailing train/val/test splits, vocabulary sizes, and number of entity tags. | `09_named_entity_recognition_lstm.ipynb` |
| `ner_small_vocab_words.txt` | Text | 350 words | 2.61 KB | Mini-benchmark vocabulary subset for fast prototyping and debugging. | `09_named_entity_recognition_lstm.ipynb` |
| `ner_small_tags_map.txt` | Text | 17 entity tags | 50 B | Tag lookup for mini-dataset split. | `09_named_entity_recognition_lstm.ipynb` |
| `ner_small_dataset_params.json` | JSON | 4 keys | 303 B | Dataset parameters for small prototyping partition. | `09_named_entity_recognition_lstm.ipynb` |

---

## 4. Corpora & Offline NLTK Resources (`data/corpora/`)

Raw linguistic text corpora and pre-bundled NLTK assets allowing full offline execution without external network calls.

### Shakespeare Corpus (`data/corpora/shakespeare/`)
Collection of 42 complete works by William Shakespeare formatted as UTF-8 plaintext files, standardized using descriptive snake_case filenames:
- **Total Files**: 42 text files
- **Total Size**: 5.34 MB (~125,000 text lines)
- **Files Include**: `hamlet.txt`, `macbeth.txt`, `othello.txt`, `romeo_and_juliet.txt`, `king_lear.txt`, `julius_caesar.txt`, `sonnets.txt`, `tempest.txt`, `midsummers_nights_dream.txt`, and historic chronicles (`king_henry_iv_part1.txt`, etc.).
- **Associated Notebooks**: `04_recurrent_neural_networks_and_scan.ipynb`, `05_gated_recurrent_units_in_trax.ipynb`, `07_deep_ngrams_language_modeling.ipynb`.

### NER Preprocessed Splits (`data/corpora/ner/` & `data/corpora/ner_small/`)
Space-separated token and tag files split into train, validation, and test partitions:
- `train_sentences.txt` (4.24 MB, 33,570 sentences) & `train_labels.txt` (1.92 MB)
- `val_sentences.txt` (911.77 KB, 7,194 sentences) & `val_labels.txt` (412.41 KB)
- `test_sentences.txt` (903.18 KB, 7,194 sentences) & `test_labels.txt` (408.71 KB)
- Associated Notebook: `09_named_entity_recognition_lstm.ipynb`.

### Pre-bundled NLTK Offline Resources (`data/corpora/nltk_data/`)
Pre-downloaded NLTK data registered automatically in `utils.py` via `nltk.data.path.insert(0, ...)`:
- `corpora/twitter_samples/`: 10,000 positive/negative sentiment tweets for Week 1 (`03_sentiment_analysis_deep_neural_networks.ipynb`).
- `corpora/stopwords/`: English stopwords lexicon.
- `corpora/wordnet/`: Full Princeton WordNet lexical database (nouns, verbs, adjectives, adverbs).
- `tokenizers/punkt/`: Punkt pre-trained sentence boundary tokenizers across multiple European languages.
- `taggers/universal_tagset/`: Mapping tables converting Penn Treebank and multilingual tagsets to universal POS tags.

---

## Automated Path Resolution in `utils` Package

The centralized `utils` package implements intelligent path resolution:
```python
from utils import resolve_path, get_vocab, get_params, load_tweets

# Resolves transparently regardless of caller working directory
vocab_file = resolve_path("ner_vocab_words.txt")
tag_file = resolve_path("ner_tags_map.txt")
questions_file = resolve_path("questions.csv")

# Local NLTK corpora are loaded with zero network dependencies
positive_tweets, negative_tweets = load_tweets()
```
