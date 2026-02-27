import streamlit as st
from phi.agent import Agent
from phi.model.groq import Groq
from phi.tools.duckduckgo import DuckDuckGo

import whisper
import ffmpeg
import tempfile
import os
from dotenv import load_dotenv


# ==============================
# Load API Key
# ==============================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()


# ==============================
# Streamlit Config
# ==============================
st.set_page_config(
    page_title="Agentic AI Video Analyzer (Audio Mode)",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Agentic AI Video Analysis System")
st.subheader("Audio Transcription + Groq LLM")


# ==============================
# Initialize Groq Agent
# ==============================
@st.cache_resource
def initialize_agent():
    return Agent(
        name="Audio Analysis Agent",
        model=Groq(
            id="llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY
        ),
        tools=[DuckDuckGo()],
        markdown=True
    )

agent = initialize_agent()


# ==============================
# Load Whisper Model
# ==============================
@st.cache_resource
def load_whisper():
    return whisper.load_model("base")

whisper_model = load_whisper()


# ==============================
# Video Upload
# ==============================
video_file = st.file_uploader(
    "Upload a video file",
    type=["mp4", "mov", "avi"]
)

if video_file:
    st.video(video_file)

    if st.button("🎧 Transcribe & Analyze"):

        try:
            # ==============================
            # Save Video Temporarily
            # ==============================
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
                temp_video.write(video_file.read())
                video_path = temp_video.name

            audio_path = video_path.replace(".mp4", ".wav")

            # ==============================
            # Extract Audio (Better Settings)
            # ==============================
            with st.spinner("🔊 Extracting audio..."):
                (
                    ffmpeg
                    .input(video_path)
                    .output(audio_path, ac=1, ar="16000")
                    .run(overwrite_output=True, quiet=True)
                )

            # ==============================
            # Transcribe Audio
            # ==============================
            with st.spinner("📝 Transcribing audio..."):
                result = whisper_model.transcribe(audio_path)
                transcript = result["text"].strip()

            st.subheader("📝 Transcript")
            st.write(transcript if transcript else "No speech detected.")

            # ==============================
            # Check If Transcript Empty
            # ==============================
            if not transcript or len(transcript) < 10:
                st.warning("⚠️ No meaningful speech detected in the video.")
                st.stop()

            # ==============================
            # Improved Prompt
            # ==============================
            prompt = f"""
You are analyzing a real video transcript.

--------------------------
TRANSCRIPT:
{transcript}
--------------------------

Your tasks:

1. Provide a clear and detailed summary.
2. Extract key events in bullet points.
3. Identify any risks or critical moments.
4. Provide practical insights.
5. Do NOT mention privacy disclaimers.
6. Do NOT say you cannot access the video.
7. Focus only on transcript content.

Give structured output.
"""

            # ==============================
            # Groq Analysis
            # ==============================
            with st.spinner("🤖 Analyzing with Groq..."):
                response = agent.run(prompt)

            st.subheader("📊 AI Analysis")
            st.markdown(response.content)

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")