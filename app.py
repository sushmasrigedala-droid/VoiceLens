"""VoiceLens: speech recognition and language detection (Streamlit + Whisper)."""
import io
import json
import time
from pathlib import Path

import streamlit as st
from deep_translator import GoogleTranslator, MyMemoryTranslator
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

NAMES = {
    "en": "English", "te": "Telugu", "hi": "Hindi", "ta": "Tamil", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali", "ur": "Urdu", "tl": "Tagalog",
    "fr": "French", "de": "German", "es": "Spanish", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
}
MAIN = ["en", "te", "hi"]
LOCALES = {
    "en": "en-GB", "te": "te-IN", "hi": "hi-IN", "ta": "ta-IN", "kn": "kn-IN", "ml": "ml-IN",
    "ko": "ko-KR", "ja": "ja-JP", "fr": "fr-FR", "de": "de-DE", "es": "es-ES", "mr": "mr-IN",
    "bn": "bn-IN", "ur": "ur-PK", "tl": "tl-PH", "zh": "zh-CN",
}
FOLDER = Path("recordings")
FOLDER.mkdir(exist_ok=True)

st.set_page_config(page_title="VoiceLens", page_icon="🎙️", layout="wide")


@st.cache_resource(show_spinner="Loading model (first run downloads it)...")
def load_model():
    return WhisperModel("small", device="cpu", compute_type="int8")


def run(data, **options):
    segments, info = load_model().transcribe(io.BytesIO(data), vad_filter=True, **options)
    return segments, info


def join(segments):
    return " ".join(segment.text.strip() for segment in segments)


def analyse(data, only_main, forced=None):
    if forced:
        segments, _ = run(data, language=forced, task="transcribe")
        text = join(segments)
        return {"language": forced, "probs": [], "text": text}
    segments, info = run(data)
    probs = dict(info.all_language_probs or [(info.language, info.language_probability)])
    if only_main:
        total = sum(probs.get(code, 0) for code in MAIN) or 1
        probs = {code: probs.get(code, 0) / total for code in MAIN}
    top = sorted(probs.items(), key=lambda item: item[1], reverse=True)[:5]
    language = top[0][0]
    if language != info.language:
        segments, _ = run(data, language=language)
    text = join(segments)
    return {"language": language, "probs": top, "text": text}


@st.cache_data(show_spinner=False)
def translate(text, source, target):
    """Cached, so the same text is requested only once."""
    if source == target:
        return text
    try:
        return GoogleTranslator(source="auto", target=target).translate(text)
    except Exception:
        # Backup service; it accepts up to 500 characters per request
        backup = MyMemoryTranslator(source=LOCALES[source], target=LOCALES[target])
        return " ".join(backup.translate(text[i:i + 500]) for i in range(0, len(text), 500))


def analyse_mixed(data):
    """Split at pauses and detect the language of each part."""
    audio = decode_audio(io.BytesIO(data))
    parts = []
    longest = {}
    for chunk in get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500)):
        piece = audio[chunk["start"]:chunk["end"]]
        _, info = load_model().transcribe(piece)
        probs = dict(info.all_language_probs or [(info.language, 1.0)])
        language = max(["en", "te", "hi", "ko"], key=lambda code: probs.get(code, 0))
        text = join(load_model().transcribe(piece, language=language)[0])
        if text:
            parts.append([language, text])
            longest[language] = longest.get(language, 0) + len(piece)
    return {"language": max(longest, key=longest.get) if longest else "en",
            "probs": [], "parts": parts, "text": " ".join(t for _, t in parts)}


def save_clip(data, name):
    path = FOLDER / f"{time.time_ns()}_{Path(name).name}"
    path.write_bytes(data)
    st.session_state.selected = path.name


def label(filename):
    stamp, name = filename.split("_", 1)
    when = time.strftime("%d %b, %I:%M %p", time.localtime(int(stamp) / 1e9))
    result = FOLDER / f"{filename}.json"
    language = ""
    if result.exists():
        code = json.loads(result.read_text())["language"]
        language = f" · {NAMES.get(code, code)}"
    return f"{name} ({when}){language}"


# A new widget key clears the recorder, so no page refresh is needed
st.session_state.setdefault("round", 0)

st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 3.5rem;}
    .hero {background: linear-gradient(135deg, #1e3a8a, #4f46e5); color: #fff;
           padding: 1.6rem 2rem; border-radius: 14px; margin-bottom: 1.2rem;}
    .hero h1 {color: #fff; font-size: 2rem; margin: 0; padding: 0;}
    .hero p {margin: .4rem 0 0; opacity: .9;}
    h3 {font-size: 1.15rem !important;}
    div.stButton > button, div.stDownloadButton > button {width: 100%; border-radius: 8px;}
    button[kind="primary"] {background: #4f46e5; border-color: #4f46e5;}
    </style>
    <div class="hero">
      <h1>VoiceLens</h1>
      <p>Speech to text, language detection and translation in one place.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
left, right = st.columns([2, 3], gap="large")

with left:
    with st.container(border=True):
        st.subheader("New recording")
        recorded = st.audio_input("Record your voice (5 seconds or more)",
                                  key=f"mic{st.session_state.round}")
        uploads = st.file_uploader("Or add audio files", type=["wav", "mp3", "m4a"],
                                   accept_multiple_files=True,
                                   key=f"files{st.session_state.round}")
        if recorded or uploads:
            if recorded:
                save_clip(recorded.getvalue(), "recording.wav")
            for file in uploads:
                save_clip(file.getvalue(), file.name)
            st.session_state.round += 1
            st.rerun()

    with st.container(border=True):
        st.subheader("Recent recordings")
        clips = sorted((p.name for p in FOLDER.iterdir() if p.suffix != ".json"),
                       reverse=True)
        if st.session_state.get("selected") not in clips:
            st.session_state.selected = clips[0] if clips else None
        if clips:
            st.radio("Select one", clips, format_func=label, key="selected")
        else:
            st.write("Nothing here yet.")

with right:
    with st.container(border=True):
        selected = st.session_state.selected
        if not selected:
            st.info("Add or record audio to begin.")
            st.stop()

        path = FOLDER / selected
        result_path = FOLDER / f"{selected}.json"
        data = path.read_bytes()
        st.audio(data)

        only_main = st.toggle("Choose only between English, Telugu and Hindi", value=False)
        choice = st.selectbox(
            "Spoken language", [None, "en", "te", "hi", "ko"],
            format_func=lambda code: NAMES.get(code, "Auto detect"),
        )
        mixed = st.checkbox("I spoke more than one language (pause between them)")
        identify, delete = st.columns(2)
        if identify.button("Identify language", type="primary"):
            try:
                with st.spinner("Listening..."):
                    result_path.write_text(json.dumps(analyse_mixed(data) if mixed
                                                      else analyse(data, only_main, choice)))
                st.rerun()
            except Exception as error:
                st.error(f"Could not process the audio: {error}")
        if delete.button("Delete recording"):
            path.unlink()
            result_path.unlink(missing_ok=True)
            st.rerun()

        if not result_path.exists():
            st.stop()
        result = json.loads(result_path.read_text())
        if not result["text"]:
            st.warning("No speech detected. Please try again.")
            st.stop()

        parts = result.get("parts") or [[result["language"], result["text"]]]
        st.subheader("Recognized text")
        for code, text in parts:
            st.success(f"**{NAMES.get(code, code)}:** {text}")

        st.subheader("Translation")
        target = st.selectbox(
            "Translate to", ["en", "te", "hi", "ta", "kn", "ml", "ko", "ja", "fr", "de", "es"],
            index=None, format_func=NAMES.get, placeholder="Choose a language",
        )
        if target:
            try:
                with st.spinner("Translating..."):
                    st.success(" ".join(translate(text, code, target) for code, text in parts))
            except Exception as error:
                st.error(f"Translation failed: {error}")

        if result["probs"]:
            st.subheader("Language probabilities")
            for code, score in result["probs"]:
                st.progress(min(float(score), 1.0),
                            text=f"**{score:.2%}**  {NAMES.get(code, code)}")
        st.download_button("Download text", result["text"], "transcript.txt")
