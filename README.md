Cross-Sell Recommender

Cross-Sell Recommender is an end-to-end machine-learning project that identifies products most often purchased together in a retail environment.
It uses association-rule learning (Apriori algorithm) on the Online Retail II Kaggle dataset and includes reproducible data-preparation scripts, a trained rules model, and an interactive Gradio web app that recommends complementary products.

Repository Layout
.
├── data/                  # Raw Kaggle CSV + cleaned transaction/catalogue data (git-ignored) (Data set not included as it is 44MB, but Github supports up to 25MB uploads) 
│   ├── raw/
│   └── processed/
├── models/                # Trained Apriori rules (.parquet) + item map
├── project/               # Gradio web app
│   ├── app.py             # Web interface entry point
│   └── requirements.txt   # Runtime dependencies (also covers training scripts)
├── src/                   # Offline data-prep & model-training scripts
│   ├── prepare_data.py
│   └── train_rules.py
└── README.md

Quick Start

These steps assume macOS/Linux with Python 3.9 or newer. Use python3 instead of python if required by your shell.

1 · Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

2 · Install dependencies
pip install --upgrade pip
pip install -r project/requirements.txt

3 · Download the dataset

Download Online Retail II from Kaggle →
https://www.kaggle.com/datasets/tunguz/online-retail-ii

Place the extracted CSV at:

data/raw/online_retail_ii.csv

4 · Clean and structure the data
python3 src/prepare_data.py


Creates:

data/processed/transactions.csv — invoice/product pairs

data/processed/catalogue.csv — unique products + metadata

5 · Train the model
python3 src/train_rules.py


Generates:

models/rules.parquet — association rules

models/items.parquet — product catalogue for the app

6 · Launch the web app
python3 project/app.py


Visit http://127.0.0.1:7860
 to explore recommendations interactively.

Data Workflow
Stage	Script	Key Outputs
Acquisition	Manual download	data/raw/online_retail_ii.csv
Cleaning & structuring	src/prepare_data.py	transactions.csv, catalogue.csv
Modeling	src/train_rules.py	rules.parquet, items.parquet
Deployment	project/app.py	Gradio web interface
Algorithm Overview

Model type: Association Rule Learning (Apriori)

Goal: Find strong “if-this-then-that” purchase relationships.

Key metrics:

Support – % of baskets containing both items.

Confidence – probability of buying B given A.

Lift – how much stronger the association is than random chance.

Example rule:

If a customer buys “Drill”, they also buy “Drill Bits” with 65 % confidence and a lift of 3.2.

Web Application

The Gradio app lets users:

Search or select one or more products.

Choose how many recommendations to see.

View the predicted complementary items with human-readable explanations of Lift and Confidence.

UI features

Searchable multi-select dropdown (no scrolling through thousands of SKUs).

Compact, collapsible layout for usability.

Table with plain-language metric descriptions.

Example User Journey

User selects: Cream Hanging Heart T-Light Holder (85123A)

Model returns:

Name	Lift	Confidence
Red Hanging Heart T-Light Holder	6.0	0.22
Zinc Metal Heart Decoration	3.5	0.09

Interpretation → These products are 3–6× more likely to be purchased together than by chance.

Datasets & Artifacts
File	Description
data/raw/online_retail_ii.csv	Public Kaggle dataset (ignored by git)
data/processed/*.csv	Cleaned, model-ready data
models/rules.parquet	Saved Apriori rules
models/items.parquet	Product catalogue
project/app.py	Interactive recommender app
Development Tips & Troubleshooting

Re-run src/prepare_data.py if you change the raw dataset.

Re-train src/train_rules.py to regenerate fresh rules.

The Gradio app runs locally; close the terminal to stop it.

Warnings about LibreSSL or Pylance imports are harmless.

Next Steps & Ideas

Add charts to visualize the strongest product pairs.

Deploy the Gradio app on Hugging Face Spaces.

Extend to collaborative filtering (customer-based).

Author: Konstantin Kolev
Machine Learning Coursework
