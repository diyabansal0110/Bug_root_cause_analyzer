# Bug Root Cause Analyzer

An AI-based Bug Root Cause Analysis system that analyzes software bug reports and predicts the most likely root-cause category.

## Project Overview

The Bug Root Cause Analyzer uses a fine-tuned Causal Language Model to classify bug reports into predefined root-cause categories.

The system takes a bug title and description as input and predicts the corresponding root-cause category.

## Key Features

- Bug title and description analysis
- Automatic root-cause classification
- Multiple predefined root-cause categories
- Dataset preparation and cleaning
- Synthetic and GitHub-based bug data
- Model fine-tuning using a Causal Language Model
- Model evaluation and confusion matrix analysis
- Streamlit-based application interface

## Project Structure

```text
Diyа_bug_root_cause_analyzer/
│
├── app.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
│
├── data/
│   └── bugs.json
│
├── bug-model-v4/
│   └── trained model files
│
└── .gitignore