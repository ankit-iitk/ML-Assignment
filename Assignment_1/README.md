# Assignment 1: Meta Data Extraction from Documents

## Objective
Build an AI/ML system to extract specific metadata fields from rental agreements provided in `.docx` and `.png` (scanned image) formats. 

**Fields Extracted:**
* Agreement Value
* Agreement Start Date
* Agreement End Date
* Renewal Notice (Days)
* Party One
* Party Two

**Constraint:** Rule-based and static conditions (e.g., Regular Expressions) were strictly prohibited.

## Solution Approach
This project models document information extraction as an **Extractive Question Answering (QA)** problem using Natural Language Processing (NLP).

1. **Text Extraction (Data Ingestion):** * Used `python-docx` to parse text natively from Word documents.
   * Used `pytesseract` (Tesseract OCR) to extract raw text from scanned `.png` images.
2. **AI/ML Model:** * Avoided all RegEx by utilizing a pre-trained Transformer model from Hugging Face (`distilbert-base-cased-distilled-squad`).
   * The raw text is passed to the model alongside explicit natural language questions (e.g., "What is the rent amount per month?"). 
   * The model calculates the start and end logits to pinpoint the exact token span containing the answer within the unstructured document context.
3. **Evaluation:** * Developed a custom evaluation script to calculate the required **Per-field Recall** metric, utilizing text normalization to account for OCR noise and spacing inconsistencies.

## Setup and Installation
To run this project, you must have Python 3.x installed along with the system-level Tesseract OCR engine.

**1. Install System Dependencies (Ubuntu/Debian/Colab):**
`sudo apt-get install tesseract-ocr -y`

**2. Install Python Packages:**
`pip install pandas pytesseract python-docx pillow transformers torch torchvision`

## Instructions to Run
1. Ensure your data is structured with `train.csv`, `test.csv`, and a `test/` directory containing the target documents.
2. Open the provided Jupyter Notebook (`Notebook_A1.ipynb`).
3. Run all cells sequentially. 
4. The notebook will process the files, run the ML predictions, output the Recall metrics to the console, and generate a final `predictions.csv` file (or JSON).