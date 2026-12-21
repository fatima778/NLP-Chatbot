# Bilingual Chatbot

Topic: Language Detection (English vs Urdu)

NLP course project. Detects whether a sentence is English or Urdu using
character n-grams and a Logistic Regression classifier.

## Run
    pip install -r requirements.txt
    python language_detection.py   # results in terminal
    python app.py                  # web interface

## Dataset
WiLI-2018 (Thoma, M.), https://doi.org/10.5281/zenodo.841984

## Limitation
Roman Urdu is only detected by a small word list, not by the trained model.

## Group members
- Fatima Khalid Siddiqui (BSE-23S-061)
- Farheen Naz (BSE-23S-109)
