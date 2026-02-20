from gtts import gTTS
import os

labels = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "Hello", "Thank you", "Yes", "No", "Good", "Morning", "Space",
    "Father", "Help", "Me", "Mother", "Name", "Please",
    "Repeat", "See you later", "What", "you", "demonstration",
    "attention", "share", "happy", "whats up", "fine", "how",
    "learn", "sorry", "where", "work", "deaf", "age", "understand",
    "ready", "school", "teacher", "oh i see", "friend", "favorite",
    "like", "don't", "have", "want", "haven't", "bathroom",
    "go", "come", "good bye", "busy", "nice to meet you",
    "okay", "here", "when", "good", "l", "they", "always",
    "care", "with", "riya"
]
os.makedirs("audio", exist_ok=True)

for label in labels:
    filename = f"audio/{label}.mp3"
    if not os.path.exists(filename):
        print(f" Generating: {label}")
        tts = gTTS(text=label, lang="en")
        tts.save(filename)
    else:
        print(f" Already exists: {label}")

print("\n All audio files generated in 'audio/' folder.")


# .\venv\Scripts\Activate   python recognize_and_speak.py
