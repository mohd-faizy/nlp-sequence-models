# Centralized Visual Assets Directory (`assets/`)

This directory contains standardized architectural diagrams, computational graphs, activation curves, and mathematical figures referenced across the 13 sequential notebooks and theoretical documentation.

All visual assets follow standardized `fig_XX_<descriptive_name>.<ext>` naming conventions while preserving legacy course aliases for 100% backward compatibility.

---

## Visual Assets Catalog

| Standardized Asset | Legacy Course Alias | Associated Notebook | Theoretical Concept Illustrated |
| :--- | :--- | :--- | :--- |
| `fig_01_relu_activation.jpg` | `relu.jpg` | `01_trax_introduction.ipynb` | ReLU activation function and piecewise linearity. |
| `fig_02_deep_neural_network_layers.jpg` | `nn.jpg` | `01_trax_introduction.ipynb` | Deep feedforward layer composition and forward propagation. |
| `fig_03_fasttext_architecture.png` | `fasttext.png` | `03_sentiment_analysis_deep_neural_networks.ipynb` | FastText classification architecture with mean embedding pooling. |
| `fig_04_fasttext_average_pooling.png` | `fast_ave.png` | `03_sentiment_analysis_deep_neural_networks.ipynb` | Vector dimension reduction via mean pooling across sequence length. |
| `fig_05_fasttext_embeddings.png` | `fast_emb.png` | `03_sentiment_analysis_deep_neural_networks.ipynb` | Word embedding lookup table mapping token IDs to dense vectors. |
| `fig_06_trax_dense_model.png` | `model.png` | `03_sentiment_analysis_deep_neural_networks.ipynb` | Trax `Serial` feedforward topology for binary sentiment output. |
| `fig_07_vanilla_rnn_cell.png` | `RNN.PNG` | `04_recurrent_neural_networks_and_scan.ipynb` | Unrolled recurrent hidden state computation and transition matrices. |
| `fig_08_gru_cell_architecture.png` | `GRU.PNG` | `04_recurrent_neural_networks_and_scan.ipynb` | Gated Recurrent Unit gating equations (reset and update gates). |
| `fig_09_gru_language_model.png` | — | `05_gated_recurrent_units_in_trax.ipynb` | Trax GRU language model sequence generator topology. |
| `fig_10_william_shakespeare.png` | `shakespeare.png` | `07_deep_ngrams_language_modeling.ipynb` | William Shakespeare portrait for generative text corpus context. |
| `fig_11_character_ngrams_pipeline.png` | `ngrams.png` | `07_deep_ngrams_language_modeling.ipynb` | Character-level sliding window tokenization and next-character target pairing. |
| `fig_12_sigmoid_tangent_vanishing_gradient.png` | `sigmoid_tangent.png` | `08_vanishing_gradients_analysis.ipynb` | Vanishing gradient behavior in Sigmoid and Tanh activations during BPTT. |
| `fig_13_named_entity_recognition_pipeline.png` | `ner.png` | `09_named_entity_recognition_lstm.ipynb` | End-to-end token classification pipeline for Named Entity Recognition. |
| `fig_14_lstm_layer_architecture.png` | `ner1.png` | `09_named_entity_recognition_lstm.ipynb` | Long Short-Term Memory cell state and gating flow diagram. |
| `fig_15_ner_lstm_classifier_flow.png` | `ner2.png` | `09_named_entity_recognition_lstm.ipynb` | Trax LSTM sequence labeling network with log-softmax outputs. |
| `fig_16_siamese_network_architecture.png` | `siamese.png` | `10_siamese_network_architecture.ipynb` | Twin-branch architecture with shared weights and cosine similarity head. |
| `fig_17_stacked_vector_batches.png` | `v1v2_stacked.png` | `11_modified_triplet_loss.ipynb` | Stacked batch matrix representation for candidate pairwise comparisons. |
| `fig_18_similarity_matrix_hard_negatives.png` | `ss_matrix.png` | `11_modified_triplet_loss.ipynb` | Pairwise cosine similarity matrix with diagonal anchors and off-diagonal negatives. |
| `fig_19_triplet_loss_positive_pull.png` | `triploss1.png`, `C3_W4_triploss1.png` | `11_modified_triplet_loss.ipynb` | Modified Triplet Loss penalty attracting anchor-positive representations. |
| `fig_20_triplet_loss_negative_push.png` | `triploss2.png`, `C3_W4_triploss2.png` | `11_modified_triplet_loss.ipynb` | Triplet loss margin enforcement repelling anchor-negative representations. |
| `fig_21_siamese_identical_twin_meme.png` | `meme.png` | `13_question_duplicates_siamese_networks.ipynb` | Visual metaphor for Siamese duplicate question detection. |
