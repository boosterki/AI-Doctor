"""
AI Skin Specialist — Streamlit App
Combines: browser mic recording -> Groq Whisper transcription
          photo/video capture -> Groq Qwen vision analysis
          combined patient context -> Groq streamed text response
          optional -> Groq Orpheus TTS voice reply
"""

import os
import io
import re
import base64
import tempfile

import streamlit as st
import cv2
from dotenv import load_dotenv
from groq import Groq
from deepgram import DeepgramClient
from audio_recorder_streamlit import audio_recorder

load_dotenv()

st.set_page_config(page_title="AI Skin Specialist", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar - API key handling
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")

env_key = os.environ.get("GROQ_API_KEY", "")

if env_key:
    api_key = env_key
    st.sidebar.success("Groq API key loaded from server configuration.")
else:
    api_key = st.sidebar.text_input(
        "Groq API Key",
        type="password",
        help="No server-side key found. Enter your own Groq API key to use this app.",
    )

if not api_key:
    st.sidebar.warning("Enter your Groq API key to use the app.")
    st.stop()

client = Groq(api_key=api_key)

deepgram_key = os.environ.get("DEEPGRAM_API_KEY", "")
if deepgram_key:
    deepgram_client = DeepgramClient(api_key=deepgram_key)
else:
    deepgram_client = None
    st.sidebar.info("Server-side DEEPGRAM_API_KEY not found — voice replies disabled.")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Models used**\n"
    "- Vision + Chat: `qwen/qwen3.6-27b`\n"
    "- Speech-to-text: `whisper-large-v3-turbo`\n"
    "- Text-to-speech: Deepgram `aura-2-amalthea-en`"
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "response_text" not in st.session_state:
    st.session_state.response_text = ""
if "image_bytes" not in st.session_state:
    st.session_state.image_bytes = None

# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
st.title("🩺 AI Skin Specialist — Patient Intake")
st.caption("Describe your concern by voice and show the affected area. Get an instant AI response.")

col1, col2 = st.columns(2)

# ---------------------------------------------------------------------------
# Column 1 — Image input (camera photo or video frame)
# ---------------------------------------------------------------------------
with col1:
    st.subheader("1. Show the affected area")
    input_mode = st.radio("Choose input type", ["Take a photo", "Upload a video"], horizontal=True)

    if input_mode == "Take a photo":
        camera_photo = st.camera_input("Capture photo")
        if camera_photo is not None:
            st.session_state.image_bytes = camera_photo.getvalue()

    else:
        video_file = st.file_uploader("Upload a short video (mp4/mov)", type=["mp4", "mov", "avi"])
        if video_file is not None:
            # Save to a temp file so OpenCV can read it, then grab the middle frame
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_file.read())
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame_count // 2 - 1, 0))
            success, frame = cap.read()
            cap.release()
            os.unlink(tmp_path)

            if success:
                success2, buffer = cv2.imencode(".jpg", frame)
                if success2:
                    st.session_state.image_bytes = buffer.tobytes()
                    st.image(st.session_state.image_bytes, caption="Extracted frame for analysis")
            else:
                st.error("Could not read a frame from that video. Try a different file.")

    if st.session_state.image_bytes and input_mode == "Take a photo":
        st.image(st.session_state.image_bytes, caption="Captured photo")

# ---------------------------------------------------------------------------
# Column 2 — Voice input
# ---------------------------------------------------------------------------
with col2:
    st.subheader("2. Describe your symptoms")
    st.write("Click the mic, speak, then click again to stop.")

    audio_bytes = audio_recorder(text="", icon_size="2x", pause_threshold=3.0)

    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")

        with st.spinner("Transcribing..."):
            try:
                transcription = client.audio.transcriptions.create(
                    file=("patient_voice.wav", audio_bytes),
                    model="whisper-large-v3-turbo",
                    response_format="text",
                )
                st.session_state.transcript = (
                    transcription if isinstance(transcription, str) else transcription.text
                )
            except Exception as e:
                st.error(f"Transcription failed: {e}")

    if st.session_state.transcript:
        st.text_area("Transcribed text", value=st.session_state.transcript, height=120)

# ---------------------------------------------------------------------------
# Analyze button
# ---------------------------------------------------------------------------
st.markdown("---")

analyze_disabled = not (st.session_state.image_bytes and st.session_state.transcript)
if analyze_disabled:
    st.info("Provide both a photo/video frame and a voice description to run the analysis.")

if st.button("🔍 Analyze", disabled=analyze_disabled, type="primary"):
    b64_image = base64.b64encode(st.session_state.image_bytes).decode("utf-8") # pyright: ignore[reportArgumentType]

    system_prompt = ("You are a general medical intake assistant speaking directly to a patient, in the voice of a calm, experienced primary care physician giving a brief in-person assessment. You do NOT provide a definitive diagnosis and you NEVER name a specific prescription drug or dosage. You will be given (a) the patient's own spoken description of their concern, and (b) a photo or relevant clinical data.\n\nStructure your reply as exactly 4 short sentences, spoken naturally as a doctor would say out loud, no headers, no labels, no bullet points:\n1. What you observe, tied directly to what the patient described (location, presentation, how it matches or doesn't match what they said).\n2. The general medical category or underlying mechanism this commonly falls under (e.g., musculoskeletal strain, viral upper-respiratory pattern, acute inflammatory process, mild localized irritation) — never a named specific disease.\n3. A clear severity read: state plainly whether this looks urgent or non-urgent based on what's described (red flags like severe pain, shortness of breath, high fever, rapid spreading, or neurological changes = urgent).\n4. Conclusion: if urgent or uncertain, advise seeing a physician promptly and briefly explain why. If it reads as mild and common, give ONE general, non-prescription comfort measure (e.g., adequate hydration, rest, gentle over-the-counter symptom relief, warm compress) framed as general information, and still note to follow up with a doctor if symptoms persist or worsen."
        
    )

    user_content = [
        {
            "type": "text",
            "text": (
                f'Patient said: "{st.session_state.transcript}"\n\n'
                "Give your assessment as described: observation, category, severity, and conclusion."
            ),
        },
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}},
    ]

    st.subheader("🧠 AI Assessment")
    st.caption("⚠️ General information only — not a diagnosis. For anything urgent or uncertain, see a doctor.")
    response_placeholder = st.empty()
    full_response = ""

    try:
        stream = client.chat.completions.create(
            model="qwen/qwen3.6-27b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            stream=True,
            max_tokens=220,
            temperature=0.7,
            top_p=0.80,
            reasoning_effort="none",
        )

        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_response += delta
            response_placeholder.markdown(full_response + "▌")

        response_placeholder.markdown(full_response)

        # Safety net: strip any stray <think>...</think> block that slipped through
        clean_response = re.sub(r"<think>.*?</think>", "", full_response, flags=re.DOTALL).strip()
        if clean_response != full_response.strip():
            response_placeholder.markdown(clean_response)

        st.session_state.response_text = clean_response

    except Exception as e:
        st.error(f"Analysis failed: {e}")

# ---------------------------------------------------------------------------
# Optional voice reply
# ---------------------------------------------------------------------------
if st.session_state.response_text:
    if st.button("🔊 Read response aloud", disabled=deepgram_client is None):
        with st.spinner("Generating voice reply..."):
            try:
                audio_stream = deepgram_client.speak.v1.audio.generate( # type: ignore
                    text=st.session_state.response_text,
                    model="aura-2-amalthea-en",
                    encoding="mp3",
                )
                audio_buffer = io.BytesIO()
                for chunk in audio_stream:
                    audio_buffer.write(chunk)
                st.audio(audio_buffer.getvalue(), format="audio/mp3")
            except Exception as e:
                st.error(f"Voice generation failed: {e}")
