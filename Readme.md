<div align="center">
  <img src="assets/banner.png" width="750" alt="banner">
</div>


<h3 align="center">Natural Language Processing with Sequence Models</h3>


<p align="center">
  <em>Specialized Implementations in Deep Neural Networks, Recurrent Networks (RNN & GRU), LSTMs, and Siamese Twin Networks</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebooks">
  <img src="https://img.shields.io/badge/Trax-Google%20Brain-FF6F00?style=for-the-badge&logo=google&logoColor=white" alt="Google Trax">
  <img src="https://img.shields.io/badge/JAX-Accelerated-0052CC?style=for-the-badge&logo=google&logoColor=white" alt="JAX">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/NLTK-NLP%20Preprocessing-154C79?style=for-the-badge&logo=python&logoColor=white" alt="NLTK">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Sequence%20Models-8A2BE2?style=for-the-badge" alt="Sequence Models">
  <a href="https://www.coursera.org/account/accomplishments/specialization/VY569JPZ3TZE">
    <img src="https://img.shields.io/badge/Certificate-Verified%20(VY569JPZ3TZE)-0056D2?style=for-the-badge&logo=coursera&logoColor=white" alt="Verified Certificate">
  </a>
</p>

<p align="center">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&logo=opensourceinitiative&logoColor=white" alt="License: MIT">
  </a>
  <img src="https://img.shields.io/badge/Maintenance-Active-brightgreen?style=for-the-badge" alt="Maintenance: Active">
  <a href="https://github.com/mohd-faizy/nlp-sequence-models/pulls">
    <img src="https://img.shields.io/badge/PRs-Welcome-2ea44f?style=for-the-badge&logo=github&logoColor=white" alt="PRs Welcome">
  </a>
  <img src="https://img.shields.io/github/repo-size/mohd-faizy/nlp-sequence-models?style=for-the-badge&logo=github&color=30363D" alt="Repo Size">
</p>

---

## Table of Contents

- [Architecture & Directory Layout](#architecture--directory-layout)
  - [Detailed Component Architecture](#detailed-component-architecture)
- [Curriculum Index & Learning Path](#curriculum-index--learning-path)
  - [Pedagogical Progression & Milestones](#pedagogical-progression--milestones)
- [Formatted Mathematical Course Notes](#formatted-mathematical-course-notes)
  - [Part 1: Deep Neural Networks & Sentiment Classification](#part-1-deep-neural-networks--sentiment-classification)
  - [Part 2: Recurrent Neural Networks & Generative Language Models](#part-2-recurrent-neural-networks--generative-language-models)
  - [Part 3: LSTMs & Named Entity Recognition (NER)](#part-3-lstms--named-entity-recognition-ner)
  - [Part 4: Siamese Twin Networks & Metric Learning](#part-4-siamese-twin-networks--metric-learning)
- [Setup & Installation](#setup--installation)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Configure Virtual Environment](#2-configure-virtual-environment)
  - [3. Install Package Dependencies](#3-install-package-dependencies)
  - [4. Offline NLTK Execution](#4-offline-nltk-execution)
  - [5. Launch Jupyter Environment](#5-launch-jupyter-environment)
- [License](#license)
- [Connect with Me](#connect-with-me)

---

<a id="architecture--directory-layout"></a>
<a id="architecture-directory-layout"></a>
## Architecture & Directory Layout

The repository is organized into a modular, production-ready directory structure separating sequential notebooks, serialized model weights, linguistic corpora, centralized visual assets, utility modules, and verification utilities:

```
.
├── 01_trax_introduction.ipynb                         # [Part 1] Trax framework, fastmath numpy & tensors
├── 02_trax_classes_and_layers.ipynb                   # [Part 1] Custom layer subclassing (Layer, forward)
├── 03_sentiment_analysis_deep_neural_networks.ipynb   # [Part 1] Assignment: Tweet sentiment classifier (DNN)
├── 04_recurrent_neural_networks_and_scan.ipynb        # [Part 2] Vanilla RNN forward step & functional scan
├── 05_gated_recurrent_units_in_trax.ipynb             # [Part 2] Gated Recurrent Units with Trax combinators
├── 06_perplexity_and_jax_numpy.ipynb                  # [Part 2] Log-likelihood & perplexity with JAX NumPy
├── 07_deep_ngrams_language_modeling.ipynb             # [Part 2] Assignment: Shakespeare character GRU model
├── 08_vanishing_gradients_analysis.ipynb              # [Part 3] Vanishing gradients & sigmoid saturation
├── 09_named_entity_recognition_lstm.ipynb             # [Part 3] Assignment: NER sequence tagging with LSTMs
├── 10_siamese_network_architecture.ipynb              # [Part 4] Constructing twin Siamese models in Trax
├── 11_modified_triplet_loss.ipynb                     # [Part 4] In-batch similarity & hard negative mining
├── 12_siamese_model_evaluation.ipynb                  # [Part 4] Cosine similarity metrics & decision threshold
├── 13_question_duplicates_siamese_networks.ipynb      # [Part 4] Assignment: Quora question duplicate classifier
│
├── assets/                                            # Publication-quality architectural schematics & plots
│
├── data/                                              # Centralized datasets, checkpoints, and corpora
│   ├── README.md                                      # Dataset catalog, schema definitions & dimension specs
│   ├── features/                                      # Supervised feature matrices & tabular evaluation sets
│   │   ├── ner_dataset.csv                            # Groningen Meaning Bank NER corpus (1.05M rows, 14.2 MB)
│   │   └── questions.csv                              # Quora Question Pairs benchmark (404K rows, 58.7 MB)
│   ├── embeddings/                                    # Pre-trained weights & intermediate model checkpoints
│   │   ├── ner_model_weights.pkl.gz                   # Pre-trained Bidirectional LSTM NER weights (18.2 MB)
│   │   ├── siamese_model_weights.pkl.gz               # Pre-trained Siamese question duplicate weights (22.7 MB)
│   │   └── ner_checkpoint_weights.pkl.gz              # Intermediate training loop checkpoint (12.1 MB)
│   ├── dictionaries/                                  # Lexicons, tag maps & partition configurations
│   │   ├── ner_vocab_words.txt                        # Complete NER word vocabulary (35,179 tokens)
│   │   ├── ner_tags_map.txt                           # Full 17-tag BIO Named Entity mapping table
│   │   ├── ner_dataset_params.json                    # Full corpus partition metadata & split counts
│   │   ├── ner_small_vocab_words.txt                  # Mini-benchmark debugging vocabulary (350 tokens)
│   │   ├── ner_small_tags_map.txt                     # Mini-benchmark 17-tag entity mapping table
│   │   └── ner_small_dataset_params.json              # Mini-benchmark partition parameters
│   └── corpora/                                       # Raw linguistic text corpora & offline NLTK bundles
│       ├── sentences.txt                              # Sequence modeling text sentence collection
│       ├── shakespeare/                               # 42 complete plaintext works by William Shakespeare (5.3 MB)
│       ├── ner/                                       # Standard train, val, and test token/tag splits
│       ├── ner_small/                                 # Fast prototyping subsets for development
│       └── nltk_data/                                 # Pre-bundled offline NLTK data (twitter_samples, wordnet, etc.)
│
├── utils/                                             # Core utility package & shared helper functions
│   ├── README.md                                      # Utility package documentation & API reference
│   ├── __init__.py                                    # Package exports (Layer, load_tweets, get_vocab, etc.)
│   ├── utils.py                                       # Core preprocessing engine & path resolution
│   └── utils_nb.py                                    # Backward-compatible wrapper module
│
├── requirements.txt                                   # Pinned production dependencies specification
├── LICENSE                                            # MIT Open-Source License definition
└── .gitignore                                         # Git ignore specifications
```

### Detailed Component Architecture

- **Sequential Notebook Curriculum (`01_` through `13_`)**:
  - **Part 1 (`01_` to `03_`)**: Establishes Trax foundations, custom layer subclassing (`tl.Layer`), and deep neural networks for Twitter sentiment classification with FastText pooling.
  - **Part 2 (`04_` to `07_`)**: Explores vanilla recurrent cells, compiles recurrent loops via functional `scan`, builds Gated Recurrent Units (GRUs), and generates Shakespearean character sequences evaluated by log perplexity.
  - **Part 3 (`08_` to `09_`)**: Analyzes vanishing/exploding gradients and activation saturation in BPTT, implements Long Short-Term Memory (LSTM) gating, and builds a Named Entity Recognition (NER) classifier with masked loss.
  - **Part 4 (`10_` to `13_`)**: Formulates metric similarity learning with weight-shared Siamese networks, constructs pairwise similarity matrices, performs hard negative mining with Modified Triplet Loss, and detects question duplicates.

- **Centralized Visual Assets (`assets/`)**:
  - Houses 21 standardized network diagrams and activation plots (`fig_01` through `fig_21`) referenced across notebooks and documentation.
  - Includes [`assets/README.md`](assets/README.md) cataloging each asset's theoretical role, associated notebook, dimensions, and legacy alias mappings.

- **Structured Data Subsystems (`data/`)**:
  - `data/features/`: Large-scale tabular feature datasets including Groningen Meaning Bank for NER (1.05M tokens) and Quora Question Pairs (404K pairs).
  - `data/embeddings/`: Serialized model weight checkpoints (`ner_model_weights.pkl.gz`, `siamese_model_weights.pkl.gz`) allowing instant offline evaluation without retraining.
  - `data/dictionaries/`: Complete lexicons, BIO tag maps, and partition parameters for full and small prototyping partitions.
  - `data/corpora/`: 42 complete plaintext works by William Shakespeare (5.3 MB), NER sentence/tag splits, and pre-bundled offline NLTK bundles (`twitter_samples`, `wordnet`, `stopwords`, `punkt`). Documented in [`data/README.md`](data/README.md).

- **Core Utility Package (`utils/`)**:
  - [`utils/`](utils/): Centralized Python package containing [`utils/__init__.py`](utils/__init__.py), [`utils/utils.py`](utils/utils.py), [`utils/utils_nb.py`](utils/utils_nb.py), and [`utils/README.md`](utils/README.md), providing dynamic path resolution (`resolve_path`), automatic offline NLTK registration, vocabulary loaders, tweet preprocessors, and custom layers.

---

<a id="curriculum-index--learning-path"></a>
<a id="curriculum-index-learning-path"></a>
## Curriculum Index & Learning Path

| Notebook | Primary Topic | Dataset / Resource |
| :--- | :--- | :--- |
| [`01_trax_introduction.ipynb`](01_trax_introduction.ipynb) | Trax Tensors, Numpy in Trax, Serial Combinator | Synthetic Tensors |
| [`02_trax_classes_and_layers.ipynb`](02_trax_classes_and_layers.ipynb) | Subclassing Custom Layers (`Layer`, `__init__`, `forward`) | Trax Layers API |
| [`03_sentiment_analysis_deep_neural_networks.ipynb`](03_sentiment_analysis_deep_neural_networks.ipynb) | Deep Neural Network Sentiment Classifier | `twitter_samples` (10K tweets) |
| [`04_recurrent_neural_networks_and_scan.ipynb`](04_recurrent_neural_networks_and_scan.ipynb) | Vanilla RNNs, GRU Forward Step, `scan` Function | Synthetic Sequences |
| [`05_gated_recurrent_units_in_trax.ipynb`](05_gated_recurrent_units_in_trax.ipynb) | GRU Architecture in Trax (`tl.GRU`) | Sequence Batches |
| [`06_perplexity_and_jax_numpy.ipynb`](06_perplexity_and_jax_numpy.ipynb) | Perplexity Calculation with JAX NumPy | Log-Likelihood Arrays |
| [`07_deep_ngrams_language_modeling.ipynb`](07_deep_ngrams_language_modeling.ipynb) | Character-Level Autoregressive Shakespeare Model | `data/corpora/shakespeare/` (42 plays) |
| [`08_vanishing_gradients_analysis.ipynb`](08_vanishing_gradients_analysis.ipynb) | Vanishing Gradients & Activation Saturation | Sigmoid & Tanh Functions |
| [`09_named_entity_recognition_lstm.ipynb`](09_named_entity_recognition_lstm.ipynb) | Named Entity Recognition with Bidirectional LSTMs | `data/features/ner_dataset.csv` |
| [`10_siamese_network_architecture.ipynb`](10_siamese_network_architecture.ipynb) | Building Siamese Architectures with Trax | Paired Sequence Batches |
| [`11_modified_triplet_loss.ipynb`](11_modified_triplet_loss.ipynb) | Hard Negative Mining & Similarity Matrices | Batch Embeddings $V_1, V_2$ |
| [`12_siamese_model_evaluation.ipynb`](12_siamese_model_evaluation.ipynb) | Evaluating Siamese Models & Cosine Accuracy | Metric Similarity Vectors |
| [`13_question_duplicates_siamese_networks.ipynb`](13_question_duplicates_siamese_networks.ipynb) | Quora Question Duplicate Detection with Siamese Nets | `data/features/questions.csv` (404K pairs) |

<a id="pedagogical-progression--milestones"></a>
<a id="pedagogical-progression-milestones"></a>
#### Pedagogical Progression & Milestones

- **Part 1 — Continuous Representations & Deep Feedforward NLP**:
  - Shift from discrete sparse frequency vectors to continuous distributed embeddings in $\mathbb{R}^d$.
  - Master Trax declarative model design using serial and parallel layer combinators.
  - Implement and evaluate a fast FastText sentiment classifier utilizing temporal mean pooling.
- **Part 2 — Temporal Recurrence & Autoregressive Generation**:
  - Address the variable sequence length problem through hidden state recurrence ($h^{\langle t \rangle}$).
  - Implement functional recurrence using JAX/Trax high-performance `scan` primitives.
  - Mitigate short-term memory constraints with Gated Recurrent Units (GRUs).
  - Train an autoregressive character language model on Shakespeare's works evaluated by perplexity.
- **Part 3 — Gradient Dynamics & Sequence Tagging**:
  - Mathematically analyze Jacobian decay and sigmoid saturation in Backpropagation Through Time (BPTT).
  - Implement Long Short-Term Memory (LSTM) networks with additive cell state conveyors.
  - Build a token-level Named Entity Recognition (NER) classifier using the BIO annotation scheme with masked loss.
- **Part 4 — Metric Learning & Siamese Twin Architectures**:
  - Transition from classification to representation learning on the unit hypersphere.
  - Construct weight-shared twin sub-networks to encode questions into symmetric metric embeddings.
  - Perform in-batch pairwise similarity computation and hard negative mining.
  - Train question deduplication models using Modified Triplet Loss on Quora Question Pairs.

---

## Formatted Mathematical Course Notes

<a id="part-1-deep-neural-networks--sentiment-classification"></a>
<a id="part-1-deep-neural-networks-sentiment-classification"></a>
<a id="week-1-deep-neural-networks--sentiment-classification"></a>
<a id="week-1-deep-neural-networks-sentiment-classification"></a>
### Part 1: Deep Neural Networks & Sentiment Classification

#### 1.1 Conceptual Foundations & Distributed Representations

- **Transition from Sparse to Dense Semantics**: Classical NLP models (e.g., Logistic Regression, Naive Bayes) represent documents using sparse, high-dimensional frequency vectors ($|V| \approx 10^4 - 10^6$), ignoring word order, synonyms, and continuous semantic relationships.
- **Distributed Representations**: Deep neural networks project vocabulary indices into continuous low-dimensional embedding spaces ($\mathbb{R}^d$, typically $d \in [50, 300]$), where geometrically proximate vectors encode semantic affinity.
- **End-to-End Feature Hierarchies**: Multi-layer feedforward networks jointly optimize word embeddings, feature combinators, and classification boundaries via gradient backpropagation without manual feature engineering.

#### 1.2 Feedforward Layer Formulation & Linear Algebra

- **Linear Affine Transformation**: For an input activation vector $a^{[l-1]}$ entering layer $l$:
  $$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$$
  - $W^{[l]} \in \mathbb{R}^{n_l \times n_{l-1}}$: Trainable weight matrix mapping representations from layer $l-1$ to layer $l$.
  - $b^{[l]} \in \mathbb{R}^{n_l}$: Trainable bias vector providing coordinate shifts independent of input values.
  - $z^{[l]} \in \mathbb{R}^{n_l}$: Linear pre-activation logit vector.
  - $a^{[l-1]} \in \mathbb{R}^{n_{l-1}}$: Activation vector from the prior layer (with network input $a^{[0]} = x$).
- **Non-Linear Activation Injection**:
  $$a^{[l]} = g(z^{[l]})$$
  - Activation functions $g(\cdot)$ prevent multi-layer networks from collapsing mathematically into a single trivial linear transformation $W_{\text{eff}} x + b_{\text{eff}}$.

#### 1.3 Activation Function Mechanics & Non-Linearity

- **Rectified Linear Unit ($\text{ReLU}$)**:
  $$\text{ReLU}(z) = \max(0, z)$$
  - **Constant Gradient**: $\frac{d}{dz}\text{ReLU}(z) = 1$ for all $z > 0$, preventing gradient saturation across deep feedforward stacks.
  - **Computational Efficiency**: Computes instantly via simple zero-threshold comparisons without expensive exponential operations.
  - **Representational Sparsity**: Enforces exact zeros for negative inputs, encouraging sparse, disentangled latent representations.
- **Sigmoid Activation**:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
  - Monotonically bounds real-valued activations to the open interval $(0, 1)$, functioning as an interpretable probability estimator for binary decisions.
- **Softmax Multi-Class Normalization**:
  $$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^C e^{z_j}}$$
  - Maps an unconstrained logit vector $z \in \mathbb{R}^C$ onto a valid probability simplex where $\sum_{i=1}^C \hat{y}_i = 1$ and $\hat{y}_i \ge 0$.

<p align="center">
  <img src="assets/fig_01_relu_activation.jpg" alt="ReLU Activation" width="55%">
</p>
<p align="center">
  <img src="assets/fig_02_deep_neural_network_layers.jpg" alt="Deep Neural Network Architecture" width="60%">
</p>

#### 1.4 FastText Architecture & Temporal Mean Pooling

- **Continuous Embedding Lookup**: Maps sparse token indices $x = [w_1, w_2, \dots, w_T]$ into continuous vectors $E(w_t) \in \mathbb{R}^d$.
- **Global Average Pooling**: Computes the mean embedding vector across the full sequence:
  $$\bar{e} = \frac{1}{T} \sum_{t=1}^T E(w_t)$$
  - Converts arbitrary-length input sequences into a standardized vector $\bar{e} \in \mathbb{R}^d$ without requiring recurrent recurrence steps.
  - Trains orders of magnitude faster than recurrent architectures while establishing a competitive baseline for document-level sentiment classification.
- **Linear Classification Head**: Projects $\bar{e}$ through an affine transformation followed by Log-Softmax to yield sentiment class distributions.

<p align="center">
  <img src="assets/fig_03_fasttext_architecture.png" alt="FastText Architecture" width="75%">
</p>
<p align="center">
  <img src="assets/fig_05_fasttext_embeddings.png" alt="FastText Word Embeddings" width="60%">
</p>
<p align="center">
  <img src="assets/fig_04_fasttext_average_pooling.png" alt="Temporal Mean Pooling" width="60%">
</p>

#### 1.5 Cross-Entropy Objective & Numerical Optimization

- **Binary Cross-Entropy Loss**: For ground-truth label $y \in \{0, 1\}$ and predicted probability $\hat{y} \in (0, 1)$:
  $$\mathcal{L}(y, \hat{y}) = - \left[ y \log \hat{y} + (1 - y) \log (1 - \hat{y}) \right]$$
  - Strictly penalizes high-confidence misclassifications (loss approaches $+\infty$ as $\hat{y} \to 0$ when $y = 1$).
- **Categorical Cross-Entropy Formulation**: For $C$-class multi-label settings:
  $$\mathcal{L}_{CE}(y, \hat{y}) = - \sum_{c=1}^C y_c \log \hat{y}_c$$
- **Numerical Stability via Log-Softmax**:
  - Direct calculation of $\log(\text{Softmax}(z))$ using the Log-Sum-Exp trick ($\log \sum_j e^{z_j} = m + \log \sum_j e^{z_j - m}$ where $m = \max_j z_j$) avoids catastrophic numerical underflow and exponent overflow.

#### 1.6 Trax Framework Implementation Workflow

- **Serial Combinator Composition**:
  - `tl.Serial(...)`: Sequentially pipelines layers, passing the output of layer $i$ directly to layer $i+1$.
  - `tl.Embedding(vocab_size, d_feature)`: Trainable lookup matrix mapping token IDs to dense embeddings.
  - `tl.Mean(axis=1)`: Aggregates token vectors across the sequence length dimension.
  - `tl.Dense(n_classes)`: Fully connected linear projection to output class logits.
  - `tl.LogSoftmax()`: Produces normalized log-probabilities for cross-entropy optimization.
- **Training Abstractions**: Orchestrated through `trax.supervised.training.Loop` with `TrainTask` (Adam optimizer, cross-entropy cost) and `EvalTask` (accuracy evaluation and checkpoint persistence).

<p align="center">
  <img src="assets/fig_06_trax_dense_model.png" alt="Trax Dense Sentiment Classifier Topology" width="70%">
</p>

---

<a id="part-2-recurrent-neural-networks--generative-language-models"></a>
<a id="part-2-recurrent-neural-networks-generative-language-models"></a>
<a id="week-2-recurrent-neural-networks--generative-language-models"></a>
<a id="week-2-recurrent-neural-networks-generative-language-models"></a>
### Part 2: Recurrent Neural Networks & Generative Language Models

#### 2.1 Theoretical Motivation for Sequential Recurrence

- **Inherent Limitations of Feedforward Classifiers**: Standard dense networks assume fixed input dimensions and treat tokens as position-independent features, ignoring temporal ordering and grammatical structure.
- **Combinatorial Bottleneck of N-Gram Models**: Classical statistical language models estimate $P(w_t \mid w_{t-n+1}, \dots, w_{t-1})$ using lookup frequency tables. Storing combinations scales exponentially as $O(|V|^n)$, causing severe data sparsity for context windows $n > 3$.
- **The Recurrent Principle**: Recurrent Neural Networks (RNNs) process variable-length token sequences sequentially, maintaining an evolving internal hidden state $h^{\langle t \rangle}$ that continuously compresses past sequential context.

#### 2.2 Vanilla Recurrent Cell Formulation

- **Recurrence Formulation**: Given input embedding $x^{\langle t \rangle}$ and previous hidden state $h^{\langle t-1 \rangle}$:
  $$h^{\langle t \rangle} = \tanh\left( W_{hh} h^{\langle t-1 \rangle} + W_{hx} x^{\langle t \rangle} + b_h \right) = \tanh\left( W_h [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_h \right)$$
  $$\hat{y}^{\langle t \rangle} = \text{Softmax}\left( W_y h^{\langle t \rangle} + b_y \right)$$
- **Parameter & Dimension Breakdown**:
  - $x^{\langle t \rangle} \in \mathbb{R}^{d_x}$: Input token representation vector at time step $t$.
  - $h^{\langle t-1 \rangle} \in \mathbb{R}^{d_h}$: Hidden state vector carrying compressed context from preceding steps $1, \dots, t-1$.
  - $[h^{\langle t-1 \rangle}, x^{\langle t \rangle}] \in \mathbb{R}^{d_h + d_x}$: Concatenated representation of preceding memory and current token input.
  - $W_h \in \mathbb{R}^{d_h \times (d_h + d_x)}$: Shared recurrent weight matrix applied identically at every sequential step.
  - $\tanh(\cdot)$: Hyperbolic tangent activation squashing hidden activations into $(-1, 1)$, preventing unbounded numerical growth over time.
  - $W_y \in \mathbb{R}^{|V| \times d_h}$ and $b_y \in \mathbb{R}^{|V|}$: Projection parameters mapping hidden vectors to vocabulary distribution logits.

<p align="center">
  <img src="assets/fig_07_vanilla_rnn_cell.png" alt="Vanilla RNN Cell" width="55%">
</p>

#### 2.3 The Functional Scan Abstraction & Hardware Acceleration

- **Loop Elimination**: Rather than executing unrolled sequential steps with procedural Python `for` loops, the `scan` primitive accumulates states functionally: $\text{scan}(f, h_0, [x_1, \dots, x_T]) \to ([h_1, \dots, h_T], h_T)$.
- **JAX JIT Acceleration**: Trax uses JAX's `jax.lax.scan` to compile recurrent loops into fused XLA GPU/TPU kernels, eliminating host-device dispatch latency and dramatically speeding up sequence training.

#### 2.4 Gated Recurrent Unit (GRU) Deep-Dive

- **Overcoming Short-Term Memory**: Standard RNNs lose long-range context because repeated non-linear squashing causes early gradient signals to dissipate. GRUs solve this by introducing continuous gating shortcuts across time steps.
- **Reset Gate ($\Gamma_r$)**:
  $$\Gamma_r = \sigma\left( W_r [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_r \right)$$
  - Controls how much historical information $h^{\langle t-1 \rangle}$ should be ignored when computing candidate memory.
  - When $\Gamma_r \to 0$, past memory is discarded, allowing the cell to flush obsolete context (e.g., at paragraph or sentence boundaries).
- **Update Gate ($\Gamma_u$)**:
  $$\Gamma_u = \sigma\left( W_u [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_u \right)$$
  - Controls the interpolation balance between the previous hidden state $h^{\langle t-1 \rangle}$ and the new candidate state $c^{\langle t \rangle}$.
  - When $\Gamma_u \to 0$, $h^{\langle t \rangle} \approx h^{\langle t-1 \rangle}$, creating an additive identity highway that preserves context across hundreds of tokens without decay.
- **Candidate Memory Cell ($c^{\langle t \rangle}$)**:
  $$c^{\langle t \rangle} = \tanh\left( W_c [\Gamma_r * h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_c \right)$$
  - Generates proposed replacement information using element-wise gated historical context.
- **Hidden State Interpolation**:
  $$h^{\langle t \rangle} = \Gamma_u * c^{\langle t \rangle} + (1 - \Gamma_u) * h^{\langle t-1 \rangle}$$
  - A convex linear combination governed by the update gate vector ($*$: Hadamard element-wise product).

<p align="center">
  <img src="assets/fig_08_gru_cell_architecture.png" alt="GRU Cell Architecture" width="60%">
</p>

#### 2.5 Autoregressive Language Modeling & Perplexity Evaluation

- **Chain Rule Sequence Factorization**: Autoregressive models factorize the joint sequence probability into a product of conditional token distributions:
  $$P(w_1, w_2, \dots, w_N) = \prod_{t=1}^N P(w_t \mid w_1, \dots, w_{t-1})$$
- **Teacher Forcing via `tl.ShiftRight`**: During training, ground-truth target tokens are shifted right by one position, preventing the network from looking ahead while predicting token $w_t$ conditioned strictly on preceding context $w_{<t}$.
- **Perplexity Metric ($\text{PP}$)**:
  $$\text{PP}(W) = P(w_1, w_2, \dots, w_N)^{-\frac{1}{N}} = \exp\left( - \frac{1}{N} \sum_{i=1}^N \log P(w_i \mid w_1, \dots, w_{i-1}) \right)$$
  - **Information Theoretic Meaning**: Perplexity equals $2^{H(P, Q)}$ (exponentiated cross-entropy loss).
  - **Branching Factor Intuition**: A perplexity of $K$ indicates the model is as uncertain as picking uniformly at random from $K$ vocabulary options; lower perplexity directly signifies superior predictive fluency.
  - **JAX Vectorized Computation**: Evaluates masked log-likelihood matrices directly using `jax.numpy.sum` over valid non-padded tokens.
- **Character-Level Language Generation**:
  - **Zero Out-of-Vocabulary**: Small character vocabularies ($\approx 256$ ASCII tokens) eliminate `<UNK>` tokens completely.
  - **Subword & Morphological Sensitivity**: Learns stems, affixes, punctuation, and author-specific linguistic patterns directly.
  - **Temperature Sampling**: Generates text by scaling logits $P(w_i) \propto \exp(z_i / T)$ ($T < 1.0$ for focused, high-likelihood generation; $T \ge 1.0$ for diverse, creative exploration).

<p align="center">
  <img src="assets/fig_09_gru_language_model.png" alt="GRU Language Model" width="75%">
</p>
<p align="center">
  <img src="assets/fig_10_william_shakespeare.png" alt="William Shakespeare Corpus" width="35%">
</p>
<p align="center">
  <img src="assets/fig_11_character_ngrams_pipeline.png" alt="Character N-grams Data Pipeline" width="75%">
</p>

---

<a id="part-3-lstms--named-entity-recognition-ner"></a>
<a id="part-3-lstms-named-entity-recognition-ner"></a>
<a id="week-3-lstms--named-entity-recognition-ner"></a>
<a id="week-3-lstms-named-entity-recognition-ner"></a>
### Part 3: LSTMs & Named Entity Recognition (NER)

#### 3.1 Sequence Labeling & The NER Objective

- **Dense Token Classification**: Unlike document classification, sequence tagging maps every individual token $x^{\langle t \rangle}$ in sequence $X = (x_1, \dots, x_T)$ to a dedicated entity tag $y^{\langle t \rangle} \in \mathcal{Y}$.
- **IOB / BIO Entity Annotation Scheme**:
  - `B-<TYPE>`: Identifies the beginning token of an entity span (e.g., `B-geo`, `B-per`, `B-org`, `B-gpe`, `B-tim`).
  - `I-<TYPE>`: Identifies continuing inside tokens within an entity span (e.g., `United` [`B-geo`] `States` [`I-geo`]).
  - `O`: Identifies outside tokens not belonging to any recognized entity span.
- **Information Extraction Value**: Automatically parses unstructured textual documents into structured knowledge bases, entity relation graphs, and downstream search indices.

<p align="center">
  <img src="assets/fig_13_named_entity_recognition_pipeline.png" alt="Named Entity Recognition Pipeline" width="75%">
</p>

#### 3.2 Vanishing Gradients & Activation Saturation

- **Backpropagation Through Time (BPTT)**: Gradients of sequence loss $\mathcal{L}$ with respect to early hidden state $h^{\langle 1 \rangle}$ expand via the multivariable chain rule as a product of Jacobian matrices:
  $$\frac{\partial \mathcal{L}}{\partial h^{\langle 1 \rangle}} = \frac{\partial \mathcal{L}}{\partial h^{\langle T \rangle}} \prod_{t=2}^T \frac{\partial h^{\langle t \rangle}}{\partial h^{\langle t-1 \rangle}}$$
- **Jacobian Decay in Standard Recurrence**:
  $$\frac{\partial h^{\langle t \rangle}}{\partial h^{\langle t-1 \rangle}} = \operatorname{diag}\left( 1 - (h^{\langle t \rangle})^2 \right) W_{hh}^T$$
- **Sigmoid Derivative Saturation**:
  - The first derivative of the sigmoid function $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ achieves its theoretical upper bound of $0.25$ strictly at $z=0$, decaying asymptotically toward zero as $|z|$ increases:
    $$\forall z \in \mathbb{R}, \quad 0 \le \sigma'(z) \le 0.25$$
  - Multiplying factors $\le 0.25$ over $T$ sequential steps causes gradient signals to decay exponentially as $(0.25)^T$. For sequence length $T=50$, gradients shrink by a factor $< 10^{-30}$, rendering early recurrent weights unable to update.
- **Exploding Gradients & Norm Clipping**:
  - When recurrent weight spectral radius satisfies $\rho(W_{hh}) > 1$, gradients grow exponentially, causing numerical overflow or `NaN`.
  - **Gradient Norm Clipping**: Rescales gradients whenever their $L_2$ norm exceeds a threshold $\tau$:
    $$g \leftarrow g \cdot \min\left(1, \frac{\tau}{\|g\|_2}\right)$$

<p align="center">
  <img src="assets/fig_12_sigmoid_tangent_vanishing_gradient.png" alt="Sigmoid Tangent & Vanishing Gradients" width="50%">
</p>

#### 3.3 Long Short-Term Memory (LSTM) Architecture

- **Linear Cell State Highway ($C^{\langle t \rangle}$)**: The LSTM cell state acts as an uninterrupted conveyor belt where information flows via linear additive updates, allowing error gradients to backpropagate across hundreds of time steps without exponential degradation.
- **Comprehensive Gating Formulations**:
  1. **Forget Gate ($f^{\langle t \rangle}$)**:
     $$f^{\langle t \rangle} = \sigma\left( W_f [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_f \right)$$
     - Regulates what proportion of the previous cell state $C^{\langle t-1 \rangle}$ is retained ($0 = \text{flush memory}$, $1 = \text{keep completely}$).
  2. **Input Gate ($i^{\langle t \rangle}$)**:
     $$i^{\langle t \rangle} = \sigma\left( W_i [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_i \right)$$
     - Controls which feature dimensions of the candidate state will be written into the cell state.
  3. **Candidate Cell State ($\tilde{C}^{\langle t \rangle}$)**:
     $$\tilde{C}^{\langle t \rangle} = \tanh\left( W_c [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_c \right)$$
     - Proposes new candidate memory vectors bounded between $-1$ and $+1$.
  4. **Cell State Additive Update ($C^{\langle t \rangle}$)**:
     $$C^{\langle t \rangle} = f^{\langle t \rangle} * C^{\langle t-1 \rangle} + i^{\langle t \rangle} * \tilde{C}^{\langle t \rangle}$$
     - Executes an element-wise combination: forgetting obsolete context while accumulating newly observed evidence.
  5. **Output Gate ($o^{\langle t \rangle}$)**:
     $$o^{\langle t \rangle} = \sigma\left( W_o [h^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_o \right)$$
     - Decides which dimensions of the updated cell state will be exposed to downstream layers.
  6. **Hidden State Emission ($h^{\langle t \rangle}$)**:
     $$h^{\langle t \rangle} = o^{\langle t \rangle} * \tanh(C^{\langle t \rangle})$$
     - Delivers the active hidden representation to the next recurrent step and the sequence classification head.

<p align="center">
  <img src="assets/fig_14_lstm_layer_architecture.png" alt="LSTM Architecture" width="70%">
</p>
<p align="center">
  <img src="assets/fig_15_ner_lstm_classifier_flow.png" alt="NER LSTM Flow" width="65%">
</p>

#### 3.4 NER Sequence Tagging Pipeline in Trax

- **Network Combinator Structure**:
  - `tl.Serial(...)`:
    - `tl.Embedding(vocab_size, d_feature)`: Projects discrete vocabulary token IDs into dense embeddings.
    - `tl.LSTM(n_units)`: Captures long-range bilateral temporal context across sequence steps.
    - `tl.Dense(n_tags)`: Linear projection mapping hidden representations to the 17 BIO entity tag logits.
    - `tl.LogSoftmax()`: Outputs normalized log-probabilities per token.
- **Mini-Batch Padding & Masked Loss**:
  - Batched sentences are padded with `<PAD>` tokens (ID 0) to equalize tensor dimensions.
  - Cross-entropy loss must mask out padding indices so non-informative padding tokens do not skew training:
    $$\mathcal{L}_{\text{masked}} = -\frac{\sum_{i=1}^B \sum_{t=1}^{T} \mathbb{I}(y_{i,t} \ne \text{PAD}) \cdot \log \hat{y}_{i,t, y_{i,t}}}{\sum_{i=1}^B \sum_{t=1}^{T} \mathbb{I}(y_{i,t} \ne \text{PAD})}$$
- **Evaluation Protocols**: Evaluates model performance via accuracy strictly on non-pad tokens, precision, recall, and class-specific F1 scores across individual entity types.

---

<a id="part-4-siamese-twin-networks--metric-learning"></a>
<a id="part-4-siamese-twin-networks-metric-learning"></a>
<a id="week-4-siamese-twin-networks--metric-learning"></a>
<a id="week-4-siamese-twin-networks-metric-learning"></a>
### Part 4: Siamese Twin Networks & Metric Learning

#### 4.1 Metric Learning & Question Deduplication

- **The Semantic Deduplication Challenge**: Detect whether two questions with completely different syntactic structures and vocabularies convey identical user intent (e.g., *"How do I learn Python?"* vs. *"What is the best roadmap for studying Python?"*).
- **Computational Inefficiency of Pairwise Classification**: Concatenating pairs into a single classifier requires $O(N^2)$ inferences to compare $N$ candidate queries against a repository, creating severe latency bottlenecks.
- **Twin Embedding Architecture**: Siamese networks map individual sentences independently into fixed-dimensional vectors: $q \to v \in \mathbb{R}^d$.
  - Embeddings are indexed offline in $O(N)$ time.
  - Real-time duplicate retrieval is reduced to sub-millisecond vector similarity search ($O(1)$ lookup via approximate nearest neighbors).
- **Weight Sharing (Twin Sub-Networks)**:
  - Both branches share identical parameters $\theta$.
  - Enforces metric symmetry: $d(q_1, q_2) = d(q_2, q_1)$.
  - Guarantees identical sentences map to exact identical coordinates ($s(q, q) = 1.0$).

<p align="center">
  <img src="assets/fig_16_siamese_network_architecture.png" alt="Siamese Twin Architecture" width="65%">
</p>
<p align="center">
  <img src="assets/fig_21_siamese_identical_twin_meme.png" alt="Siamese Question Deduplication Intuition" width="50%">
</p>

#### 4.2 Vector Normalization & Cosine Similarity

- **$L_2$ Vector Normalization**:
  $$\hat{v} = \frac{v}{\|v\|_2} = \frac{v}{\sqrt{\sum_{k=1}^d v_k^2}}$$
  - Restricts all sentence embeddings to lie on the unit hypersphere $\mathbb{S}^{d-1}$, making distance evaluations invariant to vector scale.
- **Cosine Metric**:
  $$s(v_1, v_2) = \hat{v}_1 \cdot \hat{v}_2 = \frac{v_1 \cdot v_2}{\|v_1\|_2 \|v_2\|_2} = \cos(\theta)$$
  - Range: $s \in [-1, 1]$, where $+1$ denotes identical orientation and $-1$ denotes diametric opposition.
- **Classification Decision Threshold ($\tau$)**:
  $$\hat{y} = \mathbb{I}(s(v_1, v_2) \ge \tau)$$
  - Threshold $\tau \approx 0.70 - 0.75$ is tuned on validation pairs to optimize the accuracy / F1 tradeoff.

#### 4.3 Batch-Based Hard Negative Mining

- **In-Batch Similarity Matrix Formulation**:
  - For a mini-batch of $B$ duplicate question pairs, compute normalized batch matrices $V_1 \in \mathbb{R}^{B \times d}$ and $V_2 \in \mathbb{R}^{B \times d}$.
  - The matrix product $S = V_1 V_2^T \in \mathbb{R}^{B \times B}$ computes all $B \times B$ pairwise similarities simultaneously.
- **Positive vs. Negative Pair Decomposition**:
  - **Positive Duplicates (Diagonal)**: $S_{ii} = s(A_i, P_i)$ represents the cosine similarity between anchor question $i$ and its ground-truth duplicate question $i$.
  - **Negative Non-Duplicates (Off-Diagonal)**: $S_{ij} = s(A_i, N_j)$ for $i \ne j$ represents non-duplicate pairs formed naturally across different batch rows.
  - Yields $B$ positive pairs and $B(B-1)$ negative pairs per batch without additional manual negative labeling.
- **Hard Negative Mining Strategy**:
  - Random negative pairs are often semantically distant and produce zero gradient update.
  - Hard negative mining specifically selects the closest non-duplicate question impostor:
    $$\text{closest\_neg}_i = \max_{j \ne i} S_{ij}$$
  - Forces the network to refine fine-grained semantic boundaries between subtly different questions.

<p align="center">
  <img src="assets/fig_17_stacked_vector_batches.png" alt="Stacked Batch Vector Representations" width="60%">
</p>
<p align="center">
  <img src="assets/fig_18_similarity_matrix_hard_negatives.png" alt="Cosine Similarity Matrix & Hard Negatives" width="55%">
</p>

#### 4.4 Modified Triplet Loss Formulation

- **Objective Components**: Combines two complementary penalties:
  1. **Mean Negative Loss ($\mathcal{L}_1$)**: Pushes the anchor representation away from the average negative question in the mini-batch:
     $$\mathcal{L}_1 = \max\left(0, \frac{1}{B-1} \sum_{j \ne i} s(A_i, N_j) - s(A_i, P_i) + \alpha\right)$$
  2. **Closest / Hardest Negative Loss ($\mathcal{L}_2$)**: Enforces separation from the single hardest non-duplicate impostor:
     $$\mathcal{L}_2 = \max\left(0, \max_{j \ne i} s(A_i, N_j) - s(A_i, P_i) + \alpha\right)$$
  3. **Total Modified Triplet Loss**:
     $$\mathcal{L}_{\text{Full}} = \mathcal{L}_1 + \mathcal{L}_2$$
- **Role of the Margin Parameter ($\alpha > 0$)**:
  - Enforces a minimum safety boundary ensuring $s(A, P) \ge s(A, N) + \alpha$.
  - Prevents representation collapse (the degenerate failure mode where the network maps all inputs to a trivial constant vector).
  - Guarantees positive pairs are pulled together while negative pairs are repelled past distance margin $\alpha$.

<p align="center">
  <img src="assets/fig_19_triplet_loss_positive_pull.png" alt="Positive Attraction" width="65%">
</p>
<p align="center">
  <img src="assets/fig_20_triplet_loss_negative_push.png" alt="Negative Repulsion" width="65%">
</p>

#### 4.5 Trax Siamese Architecture Pipeline

- **Sub-Network Layer Flow**:
  - `tl.Serial(...)`:
    - `tl.Embedding(vocab_size, d_feature)`: Projects token sequences into dense embeddings.
    - `tl.LSTM(n_units)`: Captures sequential word dependencies and phrasing patterns.
    - `tl.Mean(axis=1)`: Aggregates LSTM hidden outputs across the time dimension into a fixed-size vector.
    - `tl.Normalize()`: Custom $L_2$ normalization layer ensuring output embeddings lie on the unit hypersphere.
- **Twin Combinator**:
  - `tl.Parallel(sub_network, sub_network)`: Evaluates both question batches concurrently with identical shared weights.
- **Evaluation Workflow**:
  - Evaluates test accuracy using vector dot products, dynamically sweeping thresholds $\tau \in [0.1, 0.9]$ to find the optimal operating point on Quora Question Pairs ($N = 404\text{K}$).

---

<a id="setup--installation"></a>
<a id="setup-installation"></a>
## Setup & Installation

### 1. Clone the Repository

- **Repository Cloning**: Clones the complete sequential codebase, datasets, pre-trained weights, and utility package:

```bash
git clone https://github.com/username/sequence-models-nlp.git
cd sequence-models-nlp
```

### 2. Configure Virtual Environment

- **Python Version**: Recommended Python 3.10+ for seamless binary compatibility with Trax, JAX, and NumPy.
- **Environment Isolation**: Prevents dependency version conflicts with other machine learning environments:

```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate

# Activate environment (Linux / macOS)
source .venv/bin/activate
```

### 3. Install Package Dependencies

- **Reproducible Dependencies**: Installs pinned versions for Trax, JAX, JAXlib, PyTorch, NLTK, Pandas, and Jupyter from `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Offline NLTK Execution

- **Zero Internet Requirement**: All tokenizers, stemmers, stopwords, and Twitter sentiment corpora are pre-bundled in `data/corpora/nltk_data/`.
- **Dynamic Path Registration**: Importing `utils` automatically registers the local NLTK data path at index 0 of `nltk.data.path`:

```python
import utils
# NLTK data is registered at index 0 of nltk.data.path automatically
pos_tweets, neg_tweets = utils.load_tweets()
```

### 5. Launch Jupyter Environment

- **Interactive Exploration**: Launch JupyterLab or the classic notebook interface to run tutorials and assignments:

```bash
jupyter lab
# or
jupyter notebook
```

---

<a id="license"></a>
## 📄 License

This repository is licensed under the **MIT License**. See the [`LICENSE`](LICENSE) file for complete details.

---

<a id="connect-with-me"></a>
## 🔗 Connect with Me

<div align="center">

[![Portfolio](https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://mohdfaizy.vercel.app)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mohd-faizy/)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/mohd-faizy)
[![Credly](https://img.shields.io/badge/Credly-FF6B00?style=for-the-badge&logo=credly&logoColor=white)](https://www.credly.com/users/mohd-faizy)
[![Twitter](https://img.shields.io/badge/Twitter-1DA1F2?style=for-the-badge&logo=twitter&logoColor=white)](https://twitter.com/F4izy)
[![Stack Exchange](https://img.shields.io/badge/Stack_Exchange-1E5397?style=for-the-badge&logo=stack-exchange&logoColor=white)](https://ai.stackexchange.com/users/36737/faizy)

</div>
