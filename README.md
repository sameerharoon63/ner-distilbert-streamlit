
# Named Entity Recognition System

An AI-powered Named Entity Recognition application built using a fine-tuned DistilBERT Transformer model.

## Features

- Upload TXT documents
- Enter text manually
- Extract named entities automatically
- Highlight detected entities
- Display entity types and confidence scores
- View entity distribution
- Download extracted results as CSV

## Model Information

- Architecture: DistilBERT
- Base Model: distilbert-base-cased
- Dataset: OntoNotes 5.0
- Task: Token Classification
- Labels: 37 BIO labels

## Hugging Face Model

https://huggingface.co/Sameer63343/ner-distilbert-ontonotes5

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Streamlit
- Pandas

## Run Locally

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py
