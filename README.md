# Part 3: NLP and Sequence Modeling Mini Project

## Overview
This project builds an NLP pipeline to classify customer support messages by sentiment (positive, neutral, negative). It compares a traditional baseline model (Logistic Regression + TF-IDF) with a sequence-based deep learning model (LSTM using PyTorch).

## Dataset
- **File:** `customer_support_text_classification.csv`
- **Source:** [Google Drive Dataset Folder](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)
- **Size:** 1500 records
- **Target:** `sentiment_label` (positive, neutral, negative)
- **Input:** `customer_message` column

## Project Structure
    part-3-nlp-sequence-modeling/
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    └── results/
        ├── model_evaluation.csv
        └── sample_predictions.txt

## Approach
1. **Dataset Understanding** — Explored records, classes, sample text, average length, class distribution
2. **Text Preprocessing** — Lowercasing, removing special characters, tokenization, stopword removal, padding/truncating
3. **Text Vectorization** — Bag of Words and TF-IDF with explanation of why vectorization is needed
4. **Baseline Model** — Logistic Regression with TF-IDF achieving 100% accuracy (dataset is synthetic and simple)
5. **Sequence Model** — LSTM built with PyTorch achieving 96.67% test accuracy with genuine learning curve

## Results
| Model | Test Accuracy |
|---|---|
| Logistic Regression + TF-IDF | 100% (synthetic dataset) |
| LSTM (PyTorch) | 96.67% |

## Key Observations
- 100% accuracy in baseline suggests dataset labels are directly derivable from keywords
- LSTM shows more realistic learning — starts at 36% and improves to 97% over 10 epochs
- All 3 sentiment classes perform well with precision and recall above 91%

## Task 6: Attention and Transformer Reflection

**Why do RNNs struggle with long-term dependencies?**
RNNs process text word by word, passing a hidden state from one word to the next. This memory gets overwritten at every step — by the time the model reaches the end of a long sentence, early information has faded. This is the vanishing gradient problem.

**How do LSTMs help with memory?**
LSTMs introduce a cell state — a separate memory lane with three gates (input, forget, output) to control what information is kept, discarded, or passed forward. This allows important early information to survive much longer sequences.

**What does attention solve in sequence-to-sequence tasks?**
Attention allows the model to directly look back at any word in the input when generating output — instead of relying on a single compressed hidden state. This is especially powerful in translation, summarization, and question answering.

**Why are transformers important in modern NLP and Generative AI?**
Transformers use attention across the entire sequence in parallel — no more word-by-word processing. This makes them faster to train and better at capturing relationships between words regardless of distance. Models like GPT, BERT, and Claude are all built on the transformer architecture.

## How to Run
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download dataset from the Google Drive link above and place in `data/` folder
4. Open and run `notebook.ipynb`

## Requirements
- Python 3.11
- pandas
- scikit-learn
- nltk
- torch
- numpy