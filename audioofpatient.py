# Step 1: Record audio from microphone, Step 2: Convert to text
import os
import logging
import speech_recognition as sr
from pydub import AudioSegment
from io import BytesIO

# Explicitly direct pydub to your ffmpeg installation
AudioSegment.converter = r"C:\ffmpeg-8.1.2-essentials_build\bin\ffmpeg.exe"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def record_audio(file_path, timeout=20, phrase_time_limit=None):
    """
    Record audio from the microphone and save it as an MP3 file.
    Returns the recognizer's AudioData object so it can also be transcribed.
    """
    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        logging.info("Adjusting for ambient noise...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        logging.info("Start speaking now...")

        audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        logging.info("Recording complete.")

        wav_data = audio_data.get_wav_data()
        audio_segment = AudioSegment.from_wav(BytesIO(wav_data))
        audio_segment.export(file_path, format="mp3", bitrate="128k")

        logging.info(f"Audio saved to {file_path}")

    return audio_data


def transcribe_audio(audio_data):
    """
    Convert recorded AudioData into text using Google's free recognizer.
    """
    recognizer = sr.Recognizer()
    try:
        text = recognizer.recognize_google(audio_data) # pyright: ignore[reportAttributeAccessIssue]
        logging.info(f"Transcribed text: {text}")
        return text
    except sr.UnknownValueError:
        logging.error("Could not understand the audio.")
        return None
    except sr.RequestError as e:
        logging.error(f"Could not request results from Google Speech Recognition service; {e}")
        return None


if __name__ == "__main__":
    audio_filepath = "patient_voice_test.mp3"
    recorded_audio = record_audio(audio_filepath, timeout=20, phrase_time_limit=10)

    patient_text = transcribe_audio(recorded_audio)
    if patient_text:
        print(f"\nPatient said: {patient_text}")
    else:
        print("\nNo transcription was produced.")