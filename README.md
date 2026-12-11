# IMDB Movie Review Sentiment Analysis

A small PyTorch model that classifies English movie reviews as **positive** or **negative**. The model has about **1 million trainable parameters** and is trained on a subset of the IMDB dataset.

## Dataset

- Source: [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) from Hugging Face
- The original dataset has 25,000 training and 25,000 test reviews, with balanced labels (0 = negative, 1 = positive)
- To keep training fast, balanced subsets are used:

| Split      | Reviews |
|------------|---------|
| Train      | 4,000   |
| Validation | 1,000   |
| Test       | 2,000   |

## Preprocessing

1. Lowercase the text and remove `<br />` tags
2. Split the text into words with a regular expression
3. Build a vocabulary of the 10,000 most frequent training words (including `<PAD>` and `<UNK>`)
4. Convert each review to word IDs, cut or pad to a fixed length of 200

## Model

| Layer | Details |
|-------|---------|
| Embedding | 10,000 words × 100 dimensions (`<PAD>` ignored) |
| Mean pooling | Average of the word vectors, ignoring padding |
| Linear | 100 → 100, followed by ReLU |
| Dropout | 0.3 |
| Linear (output) | 100 → 2 classes |

Total trainable parameters: **1,010,302**

## Training

- Loss: Cross-entropy
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Epochs: 5
- The model with the best validation accuracy is saved

## Results

| Metric    | Value |
|-----------|-------|
| Accuracy  | TBD   |
| Precision | TBD   |
| Recall    | TBD   |
| F1 score  | TBD   |

## Files

- `sentiment_analysis.ipynb` — the full notebook (data, training, evaluation, prediction)
- `best_sentiment_model.pth` — saved model weights
- `vocab.json` — word-to-ID vocabulary
- `config.json` — model settings (`max_len`, `embedding_dim`, `hidden_dim`, `vocab_size`)

## How to run

The notebook was written for Google Colab with a GPU. Open it and run the cells in order. The libraries used are:

```
torch
datasets
scikit-learn
```

At the end of the notebook, the `predict_sentiment(text)` function returns the predicted label and the confidence, and an interactive loop lets you type your own reviews.
