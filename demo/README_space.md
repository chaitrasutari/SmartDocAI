---
title: SmartDoc AI
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: demo/app.py
pinned: false
license: mit
---

# SmartDoc AI

Upload a PDF or a scan. It reads the text, summarizes it, indexes it for
semantic search, and answers questions with the page each answer came from.

Embeddings come from `all-MiniLM-L6-v2` and answers from BERT fine-tuned on
SQuAD 2.0, which can abstain when the document does not contain the answer.

Source: https://github.com/chaitrasutari/SmartDocAI
