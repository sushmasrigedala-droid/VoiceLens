# VoiceLens - Multilingual Speech Recognition and Language Detection

Record or upload speech, detect its language, read the text and translate it.

## Features
- Microphone recording and audio upload, with saved recording history
- Automatic language detection, or manual language selection
- Mixed-language mode (split at pauses; English, Telugu, Hindi, Korean)
- Translation into other languages and transcript download

## Tech
Python, Streamlit, faster-whisper (pretrained Whisper "small" model), deep-translator

## Run
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
Short or noisy clips can be detected wrongly. Telugu text is less accurate than English.
Translation needs internet and sends the text to an online service.
