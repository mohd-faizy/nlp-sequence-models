# Centralized Visual Assets Directory (`assets/`)

This directory contains standardized, publication-quality architectural schematics, computational graphs, activation curves, and mathematical diagrams referenced across the 13 sequential notebooks and theoretical documentation.

All visual assets follow standardized `fig_XX_<descriptive_name>.<ext>` naming conventions. Legacy course aliases have been consolidated into these canonical assets, with backward-compatibility preserved programmatically via `utils.resolve_path()` in `utils/utils.py`.

---

## Visual Assets Catalog

| Standardized Asset | Dimensions | Associated Notebook(s) | Theoretical Concept Illustrated | Legacy Alias (Resolved via `utils.py`) |
| :--- | :--- | :--- | :--- | :--- |
| `banner.png` | 1500 × 500 | `Readme.md` | Repository header banner with sequence models taxonomy. | — |
| `fig_01_relu_activation.jpg` | 1284 × 674 | `01_trax_introduction.ipynb`<br>`03_sentiment_analysis_deep_neural_networks.ipynb` | ReLU activation function and piecewise linearity ($y = \max(0, x)$). | `relu.jpg` |
| `fig_02_deep_neural_network_layers.jpg` | 824 × 592 | `03_sentiment_analysis_deep_neural_networks.ipynb` | Deep feedforward layer composition and forward propagation. | `nn.jpg` |
| `fig_03_fasttext_architecture.png` | 1034 × 252 | `03_sentiment_analysis_deep_neural_networks.ipynb` | FastText classification architecture with mean embedding pooling. | `fasttext.png` |
| `fig_04_fasttext_average_pooling.png` | 1262 × 826 | `03_sentiment_analysis_deep_neural_networks.ipynb` | Vector dimension reduction via mean pooling across sequence length. | `fast_ave.png` |
| `fig_05_fasttext_embeddings.png` | 1282 × 638 | `03_sentiment_analysis_deep_neural_networks.ipynb` | Word embedding lookup table mapping token IDs to dense vectors. | `fast_emb.png` |
| `fig_06_trax_dense_model.png` | 1812 × 552 | `03_sentiment_analysis_deep_neural_networks.ipynb` | Trax `Serial` feedforward topology for binary sentiment output. | `model.png` (dense) |
| `fig_07_vanilla_rnn_cell.png` | 1200 × 675 | `04_recurrent_neural_networks_and_scan.ipynb` | Unrolled recurrent hidden state computation and transition matrices. | `RNN.PNG` |
| `fig_08_gru_cell_architecture.png` | 1350 × 750 | `04_recurrent_neural_networks_and_scan.ipynb` | Gated Recurrent Unit gating equations (reset and update gates). | `GRU.PNG` |
| `fig_09_gru_language_model.png` | 1686 × 450 | `07_deep_ngrams_language_modeling.ipynb` | Trax GRU language model sequence generator topology. | `model.png` (GRU) |
| `fig_10_william_shakespeare.png` | 748 × 962 | `07_deep_ngrams_language_modeling.ipynb` | William Shakespeare portrait for generative text corpus context. | `shakespeare.png` |
| `fig_11_character_ngrams_pipeline.png` | 1602 × 560 | `07_deep_ngrams_language_modeling.ipynb` | Character-level sliding window tokenization and next-character target pairing. | `ngrams.png` |
| `fig_12_sigmoid_tangent_vanishing_gradient.png` | 1050 × 600 | `08_vanishing_gradients_analysis.ipynb` | Vanishing gradient behavior in Sigmoid and Tanh activations during BPTT. | `sigmoid_tangent.png` |
| `fig_13_named_entity_recognition_pipeline.png` | 1902 × 500 | `09_named_entity_recognition_lstm.ipynb` | End-to-end token classification pipeline for Named Entity Recognition. | `ner.png` |
| `fig_14_lstm_layer_architecture.png` | 1776 × 588 | `09_named_entity_recognition_lstm.ipynb` | Long Short-Term Memory cell state and gating flow diagram. | `ner1.png` |
| `fig_15_ner_lstm_classifier_flow.png` | 1610 × 582 | `09_named_entity_recognition_lstm.ipynb` | Trax LSTM sequence labeling network with log-softmax outputs. | `ner2.png` |
| `fig_16_siamese_network_architecture.png` | 1566 × 720 | `10_siamese_network_architecture.ipynb`<br>`13_question_duplicates_siamese_networks.ipynb` | Twin-branch architecture with shared weights and cosine similarity head. | `siamese.png` |
| `fig_17_stacked_vector_batches.png` | 1200 × 570 | `11_modified_triplet_loss.ipynb` | Stacked batch matrix representation for candidate pairwise comparisons. | `v1v2_stacked.png` |
| `fig_18_similarity_matrix_hard_negatives.png` | 900 × 750 | `11_modified_triplet_loss.ipynb` | Pairwise cosine similarity matrix with diagonal anchors and off-diagonal negatives. | `ss_matrix.png` |
| `fig_19_triplet_loss_positive_pull.png` | 1021 × 229 | `11_modified_triplet_loss.ipynb`<br>`13_question_duplicates_siamese_networks.ipynb` | Modified Triplet Loss penalty attracting anchor-positive representations. | `triploss1.png`<br>`C3_W4_triploss1.png` |
| `fig_20_triplet_loss_negative_push.png` | 959 × 236 | `11_modified_triplet_loss.ipynb`<br>`13_question_duplicates_siamese_networks.ipynb` | Triplet loss margin enforcement repelling anchor-negative representations. | `triploss2.png`<br>`C3_W4_triploss2.png` |
| `fig_21_siamese_identical_twin_meme.png` | 1672 × 944 | `13_question_duplicates_siamese_networks.ipynb` | Visual metaphor for Siamese duplicate question detection. | `meme.png` |

---

## Programmatic Path Resolution

If legacy scripts or external code access legacy asset names, `utils.resolve_path()` automatically maps legacy names to canonical `fig_XX` assets:

```python
from utils import resolve_path

# Resolves automatically to assets/fig_01_relu_activation.jpg
relu_path = resolve_path("relu.jpg")

# Resolves automatically to assets/fig_16_siamese_network_architecture.png
siamese_path = resolve_path("siamese.png")
```
