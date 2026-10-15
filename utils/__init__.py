"""
Core utility package for NLP with Sequence Models.
Provides preprocessing, dataset loaders, layer classes, metric calculations,
intelligent path resolution, and automatic offline NLTK registration.
"""

from .utils import (
    ROOT_DIR,
    UTILS_DIR,
    NLTK_LOCAL_PATH,
    PATH_CATALOG,
    resolve_path,
    process_tweet,
    load_tweets,
    get_vocab,
    get_params,
    get_dict,
    Layer,
    get_batch,
    batchify,
    detach,
    cosine_similarity,
    triplet_loss,
    compute_accuracy,
    nltk,
)
from . import utils_nb

__all__ = [
    "ROOT_DIR",
    "UTILS_DIR",
    "NLTK_LOCAL_PATH",
    "PATH_CATALOG",
    "resolve_path",
    "process_tweet",
    "load_tweets",
    "get_vocab",
    "get_params",
    "get_dict",
    "Layer",
    "get_batch",
    "batchify",
    "detach",
    "cosine_similarity",
    "triplet_loss",
    "compute_accuracy",
    "nltk",
    "utils_nb",
]
