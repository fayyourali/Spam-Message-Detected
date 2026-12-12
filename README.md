# AI Spam & Phishing Message Detector

A command-line machine learning and NLP application built in Python that classifies incoming text messages as **Spam/Scam** or **Safe (Inbox)**, routes detected spam messages into a persistent Spam Box (`spam_box.json`), and supports loading training data from an Excel file (`messages_data.xlsx`).

## Features
- **Excel-Driven Training Data:** Loads labeled training messages (`message` and `label` columns) from `messages_data.xlsx` via `pandas` and `openpyxl`.
- **NLP & ML Pipeline:** Converts text features using `TfidfVectorizer` and trains a `MultinomialNB` classifier (`scikit-learn`), with train-test accuracy evaluation when enough records are present.
- **Interactive CLI & Folder Routing:** Accepts live user messages in the terminal, shows prediction confidence scores, routes spam to `spam_box.json`, keeps safe items in `inbox`, and lets you inspect both folders with the `boxes` command.

## Tech Stack
- **Language:** Python
- **Libraries:** `pandas`, `scikit-learn`

