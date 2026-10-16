"""
Unified utilities module for NLP with Sequence Models.
Consolidates preprocessing, dataset loaders, linear algebra, custom neural network layers,
and automatic offline NLTK corpora registration.
"""

import os
import re
import string
import json
import gzip
import pickle
import numpy as np

# ---------------------------------------------------------------------------
# Path & Directory Resolution
# ---------------------------------------------------------------------------
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(_CURRENT_DIR) in ("utils", "utility"):
    ROOT_DIR = os.path.dirname(_CURRENT_DIR)
    UTILS_DIR = _CURRENT_DIR
else:
    ROOT_DIR = _CURRENT_DIR
    UTILS_DIR = os.path.join(ROOT_DIR, "utils")

# ---------------------------------------------------------------------------
# Offline NLTK Corpora Auto-Registration
# ---------------------------------------------------------------------------
NLTK_LOCAL_PATH = os.path.join(ROOT_DIR, "data", "corpora", "nltk_data")

try:
    import nltk
    if os.path.isdir(NLTK_LOCAL_PATH) and NLTK_LOCAL_PATH not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_LOCAL_PATH)
except ImportError:
    nltk = None

# Initialize tokenizers and stemmers lazily or if available
tweet_tokenizer = None
stopwords_english = None
stemmer = None

if nltk is not None:
    try:
        from nltk.tokenize import TweetTokenizer
        from nltk.corpus import stopwords, twitter_samples
        from nltk.stem import PorterStemmer

        tweet_tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
        stemmer = PorterStemmer()
        try:
            stopwords_english = set(stopwords.words("english"))
        except Exception:
            stopwords_english = set()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Intelligent Path Resolution
# ---------------------------------------------------------------------------
PATH_CATALOG = {
    # Tabular features
    "ner_dataset.csv": os.path.join(ROOT_DIR, "data", "features", "ner_dataset.csv"),
    "questions.csv": os.path.join(ROOT_DIR, "data", "features", "questions.csv"),

    # Embeddings & Pre-trained weights
    "model.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "ner_model_weights.pkl.gz"),
    "model/model.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "siamese_model_weights.pkl.gz"),
    "ner_model_weights.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "ner_model_weights.pkl.gz"),
    "siamese_model_weights.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "siamese_model_weights.pkl.gz"),
    "ner_checkpoint_weights.pkl.gz": os.path.join(ROOT_DIR, "data", "embeddings", "ner_checkpoint_weights.pkl.gz"),

    # Dictionaries & Vocabularies
    "words.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_vocab_words.txt"),
    "tags.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_tags_map.txt"),
    "data/large/words.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_vocab_words.txt"),
    "data/large/tags.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_tags_map.txt"),
    "data/small/words.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_small_vocab_words.txt"),
    "data/small/tags.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_small_tags_map.txt"),
    "ner_vocab_words.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_vocab_words.txt"),
    "ner_tags_map.txt": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_tags_map.txt"),
    "ner_dataset_params.json": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_dataset_params.json"),
    "data/large/dataset_params.json": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_dataset_params.json"),
    "data/small/dataset_params.json": os.path.join(ROOT_DIR, "data", "dictionaries", "ner_small_dataset_params.json"),

    # Text Corpora
    "sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "sentences.txt"),
    "data/large/train/sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner", "train_sentences.txt"),
    "data/large/train/labels.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner", "train_labels.txt"),
    "data/large/val/sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner", "val_sentences.txt"),
    "data/large/val/labels.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner", "val_labels.txt"),
    "data/large/test/sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner", "test_sentences.txt"),
    "data/large/test/labels.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner", "test_labels.txt"),
    "data/small/train/sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner_small", "train_sentences.txt"),
    "data/small/train/labels.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner_small", "train_labels.txt"),
    "data/small/val/sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner_small", "val_sentences.txt"),
    "data/small/val/labels.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner_small", "val_labels.txt"),
    "data/small/test/sentences.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner_small", "test_sentences.txt"),
    "data/small/test/labels.txt": os.path.join(ROOT_DIR, "data", "corpora", "ner_small", "test_labels.txt"),
    "data/": os.path.join(ROOT_DIR, "data", "corpora", "shakespeare"),
    "data/corpora/shakespeare/": os.path.join(ROOT_DIR, "data", "corpora", "shakespeare"),

    # Assets & Diagrams
    "relu.jpg": os.path.join(ROOT_DIR, "assets", "fig_01_relu_activation.jpg"),
    "nn.jpg": os.path.join(ROOT_DIR, "assets", "fig_02_deep_neural_network_layers.jpg"),
    "fasttext.png": os.path.join(ROOT_DIR, "assets", "fig_03_fasttext_architecture.png"),
    "fast_ave.png": os.path.join(ROOT_DIR, "assets", "fig_04_fasttext_average_pooling.png"),
    "fast_emb.png": os.path.join(ROOT_DIR, "assets", "fig_05_fasttext_embeddings.png"),
    "model.png": os.path.join(ROOT_DIR, "assets", "fig_09_gru_language_model.png"),
    "RNN.PNG": os.path.join(ROOT_DIR, "assets", "fig_07_vanilla_rnn_cell.png"),
    "GRU.PNG": os.path.join(ROOT_DIR, "assets", "fig_08_gru_cell_architecture.png"),
    "shakespeare.png": os.path.join(ROOT_DIR, "assets", "fig_10_william_shakespeare.png"),
    "ngrams.png": os.path.join(ROOT_DIR, "assets", "fig_11_character_ngrams_pipeline.png"),
    "sigmoid_tangent.png": os.path.join(ROOT_DIR, "assets", "fig_12_sigmoid_tangent_vanishing_gradient.png"),
    "ner.png": os.path.join(ROOT_DIR, "assets", "fig_13_named_entity_recognition_pipeline.png"),
    "ner1.png": os.path.join(ROOT_DIR, "assets", "fig_14_lstm_layer_architecture.png"),
    "ner2.png": os.path.join(ROOT_DIR, "assets", "fig_15_ner_lstm_classifier_flow.png"),
    "siamese.png": os.path.join(ROOT_DIR, "assets", "fig_16_siamese_network_architecture.png"),
    "v1v2_stacked.png": os.path.join(ROOT_DIR, "assets", "fig_17_stacked_vector_batches.png"),
    "ss_matrix.png": os.path.join(ROOT_DIR, "assets", "fig_18_similarity_matrix_hard_negatives.png"),
    "triploss1.png": os.path.join(ROOT_DIR, "assets", "fig_19_triplet_loss_positive_pull.png"),
    "triploss2.png": os.path.join(ROOT_DIR, "assets", "fig_20_triplet_loss_negative_push.png"),
    "C3_W4_triploss1.png": os.path.join(ROOT_DIR, "assets", "fig_19_triplet_loss_positive_pull.png"),
    "C3_W4_triploss2.png": os.path.join(ROOT_DIR, "assets", "fig_20_triplet_loss_negative_push.png"),
    "meme.png": os.path.join(ROOT_DIR, "assets", "fig_21_siamese_identical_twin_meme.png"),
}



def resolve_path(filepath, category=None):
    """
    Intelligently resolves a file or folder path into the reorganized repository structure.
    Checks exact matches, known catalog mappings, and subdirectories under data/ and assets/.
    """
    if not filepath:
        return filepath

    # Direct existing path
    if os.path.exists(filepath):
        return filepath

    # Root-relative path
    rel_candidate = os.path.join(ROOT_DIR, filepath)
    if os.path.exists(rel_candidate):
        return rel_candidate

    # Normalized lookup key
    norm_key = filepath.replace("\\", "/")
    if norm_key in PATH_CATALOG and os.path.exists(PATH_CATALOG[norm_key]):
        return PATH_CATALOG[norm_key]

    base_name = os.path.basename(filepath)
    if base_name in PATH_CATALOG and os.path.exists(PATH_CATALOG[base_name]):
        return PATH_CATALOG[base_name]

    # Search in standardized directories
    search_dirs = [
        os.path.join(ROOT_DIR, "data", "features"),
        os.path.join(ROOT_DIR, "data", "embeddings"),
        os.path.join(ROOT_DIR, "data", "dictionaries"),
        os.path.join(ROOT_DIR, "data", "corpora"),
        os.path.join(ROOT_DIR, "data", "corpora", "ner"),
        os.path.join(ROOT_DIR, "data", "corpora", "shakespeare"),
        os.path.join(ROOT_DIR, "assets"),
    ]

    for s_dir in search_dirs:
        candidate = os.path.join(s_dir, base_name)
        if os.path.exists(candidate):
            return candidate

    return filepath


# ---------------------------------------------------------------------------
# Preprocessing & Tweet Helpers
# ---------------------------------------------------------------------------
def process_tweet(tweet):
    """
    Cleans, tokenizes, and stems a tweet string.
    Removes hyperlinks, retweets markers, stock tickers, and punctuation.
    """
    global tweet_tokenizer, stopwords_english, stemmer
    if tweet_tokenizer is None:
        from nltk.tokenize import TweetTokenizer
        tweet_tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
    if stemmer is None:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
    if stopwords_english is None:
        from nltk.corpus import stopwords
        stopwords_english = set(stopwords.words("english"))

    tweet = re.sub(r"\$\w*", "", tweet)
    tweet = re.sub(r"^RT[\s]+", "", tweet)
    tweet = re.sub(r"https?://.*[\r\n]*", "", tweet)
    tweet = re.sub(r"#", "", tweet)

    tokens = tweet_tokenizer.tokenize(tweet)
    clean_tokens = []
    for word in tokens:
        if word not in stopwords_english and word not in string.punctuation:
            clean_tokens.append(stemmer.stem(word))
    return clean_tokens


def load_tweets():
    """
    Loads positive and negative sentiment tweets from NLTK twitter_samples.
    """
    from nltk.corpus import twitter_samples
    all_positive = twitter_samples.strings("positive_tweets.json")
    all_negative = twitter_samples.strings("negative_tweets.json")
    return all_positive, all_negative


# ---------------------------------------------------------------------------
# Named Entity Recognition (NER) Helpers
# ---------------------------------------------------------------------------
def get_vocab(vocab_path=None, tags_path=None):
    """
    Loads vocabulary and entity tags lookup tables.
    Intelligently resolves default paths to data/dictionaries/.
    """
    if vocab_path is None:
        vocab_path = resolve_path("ner_vocab_words.txt")
    else:
        vocab_path = resolve_path(vocab_path)

    if tags_path is None:
        tags_path = resolve_path("ner_tags_map.txt")
    else:
        tags_path = resolve_path(tags_path)

    vocab = {}
    with open(vocab_path, "r", encoding="utf-8", errors="ignore") as f:
        for i, word in enumerate(f.read().splitlines()):
            vocab[word] = i
    vocab["<PAD>"] = len(vocab)

    tag_map = {}
    with open(tags_path, "r", encoding="utf-8", errors="ignore") as f:
        for i, tag in enumerate(f.read().splitlines()):
            tag_map[tag] = i

    return vocab, tag_map


def get_params(vocab, tag_map, sentences_file, labels_file):
    """
    Converts sentences and tag files into integer indexed sequences.
    """
    sentences_file = resolve_path(sentences_file)
    labels_file = resolve_path(labels_file)

    sentences = []
    labels = []

    with open(sentences_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f.read().splitlines():
            s = [vocab[tok] if tok in vocab else vocab.get("UNK", 0) for tok in line.split(" ")]
            sentences.append(s)

    with open(labels_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f.read().splitlines():
            l = [tag_map[lbl] for lbl in line.split(" ")]
            labels.append(l)

    return sentences, labels, len(sentences)


def get_dict(file_path=None):
    """
    Intelligent dictionary / analogy lookup loader.
    """
    if file_path is None:
        return {}
    file_path = resolve_path(file_path)
    if not os.path.exists(file_path):
        return {}
    mapping = {}
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[parts[0]] = parts[1]
    return mapping


# ---------------------------------------------------------------------------
# Trax Custom Layer Base Class
# ---------------------------------------------------------------------------
class Layer(object):
    """Base class for layers in Trax and custom neural frameworks."""
    def __init__(self):
        self.weights = None

    def forward(self, x):
        raise NotImplementedError

    def init_weights_and_state(self, input_signature, random_key):
        pass

    def init(self, input_signature, random_key):
        self.init_weights_and_state(input_signature, random_key)
        return self.weights

    def __call__(self, x):
        return self.forward(x)


# ---------------------------------------------------------------------------
# Linear Algebra, Batching & Sequence Modeling Utilities
# ---------------------------------------------------------------------------
def get_batch(source, i, bptt=35):
    """Returns sequence data and target batch for language modeling."""
    seq_len = min(bptt, len(source) - 1 - i)
    data = source[i:i + seq_len]
    target = source[i + 1:i + 1 + seq_len]
    if hasattr(target, "view"):
        target = target.view(-1)
    return data, target


def batchify(data, bsz):
    """Divides sequence dataset into bsz contiguous parts."""
    nbatch = data.size(0) // bsz
    data = data.narrow(0, 0, nbatch * bsz)
    data = data.view(bsz, -1).t().contiguous()
    return data


def detach(hidden):
    """Detaches tensors recursively from computation graph."""
    try:
        import torch
        if isinstance(hidden, torch.Tensor):
            return hidden.detach()
    except ImportError:
        pass
    if isinstance(hidden, (tuple, list)):
        return tuple(detach(v) for v in hidden)
    return hidden


def cosine_similarity(v1, v2):
    """Calculates cosine similarity between vectors or matrices."""
    v1_norm = np.linalg.norm(v1, axis=-1, keepdims=True)
    v2_norm = np.linalg.norm(v2, axis=-1, keepdims=True)
    return np.dot(v1, v2.T) / (v1_norm * v2_norm.T + 1e-8)


def triplet_loss(anchor, positive, negative, margin=0.25):
    """Computes basic triplet loss."""
    d_pos = np.linalg.norm(anchor - positive, axis=-1)
    d_neg = np.linalg.norm(anchor - negative, axis=-1)
    return np.maximum(0.0, d_pos - d_neg + margin)


def compute_accuracy(preds, labels):
    """Computes classification accuracy."""
    preds_arr = np.asarray(preds)
    labels_arr = np.asarray(labels)
    if preds_arr.ndim > 1:
        preds_arr = np.argmax(preds_arr, axis=-1)
    return np.mean(preds_arr == labels_arr)
