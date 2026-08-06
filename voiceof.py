import os
import platform
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from deepgram import DeepgramClient
from playsound import playsound

load_dotenv()

text = 'hii how are you baby how are you tell me please'
api_key = os.environ.get('DEEPGRAM_API_KEY')

deepgram = DeepgramClient(api_key=api_key)

audio = deepgram.speak.v1.audio.generate(
    text=text,
    model='aura-2-amalthea-en',
    encoding='mp3'
)

# Save audio
audio_file = 'test.mp3'
audio_path = Path(__file__).with_name(audio_file)
with audio_path.open("wb") as file:
    for chunk in audio:
        file.write(chunk)

print(f"Audio saved to: {audio_path}")

# Play audio
system_os = platform.system()

if system_os == "Darwin":  # macOS
    subprocess.run(["afplay", str(audio_path)])
elif system_os == "Windows":
    playsound(str(audio_path))
else:  # Linux
    subprocess.run(["xdg-open", str(audio_path)])

print("Playback finished.")