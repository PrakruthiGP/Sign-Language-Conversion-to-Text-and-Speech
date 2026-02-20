import cv2
import mediapipe as mp
import numpy as np
import joblib
import os
import threading
import pygame
from gtts import gTTS

model = joblib.load("model/gesture_model.pkl")

pygame.mixer.init()


def play_audio_async(word):
    def audio_thread():
        filename = f"audio/{word}.mp3"
        if os.path.exists(filename):
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                continue
        else:
            print(f" No audio file found for: {word}")
    threading.Thread(target=audio_thread, daemon=True).start()


def speak_sentence_async(text):
    def sentence_thread():
        try:
            tts = gTTS(text=text, lang="en")
            temp_file = "temp_sentence.mp3"
            tts.save(temp_file)
            pygame.mixer.music.load(temp_file)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                continue
            os.remove(temp_file)
        except Exception as e:
            print(f"Error speaking sentence: {e}")
    threading.Thread(target=sentence_thread, daemon=True).start()


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print(
    "\n🎥 Webcam is on. Show your hand gesture. "
    "Press 'a' to confirm a word, 'b' to delete last word, "
    "'s' to speak full sentence, UP/DOWN arrows to scroll, 'q' to quit.\n"
)

last_prediction = None
gesture_visible = False

sentence_text = ""
current_word = ""

confirmed_tokens = []


scroll_offset = 0
scroll_step = 1

KEY_UP_CODES = {82, 2490368}
KEY_DOWN_CODES = {84, 2621440}

cv2.namedWindow("Accumulated Sentence", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(
    "Accumulated Sentence",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN,
)

COMBINE_WORDS = {
    "is", "in", "it", "an", "as", "at", "be", "by", "do", "go",
    "he", "if", "me", "my", "no", "of", "on", "or", "so", "to",
    "us", "we", "they", "the", "for", "and", "not", "but", "you", "are",
    "was", "your", "my", "all", "this", "am", "with",
    "always", "care", "riya"
}

MAX_COMBINE_LEN = 6
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        if not gesture_visible:
            last_prediction = None
            gesture_visible = True

        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
            )

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            landmarks = np.array(landmarks).reshape(1, -1)

            try:
                prediction = model.predict(landmarks)[0]

                if prediction != last_prediction:
                    print(f" Detected: {prediction}")
                    last_prediction = prediction
                    current_word = prediction

                cv2.putText(
                    frame,
                    f"Prediction: {prediction}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

            except Exception as e:
                print(f"Prediction error: {e}")
    else:
        if gesture_visible:
            gesture_visible = False
            print(" Hand disappeared")

    cv2.imshow("Real-Time Gesture Recognition", frame)

    screen_height, screen_width = 800, 1400
    sentence_img = 255 * np.ones(
        (screen_height, screen_width, 3), dtype=np.uint8
    )

    cv2.putText(
        sentence_img,
        "Sentence:",
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 0, 0),
        4,
    )

    if current_word:
        cv2.putText(
            sentence_img,
            f"Current: {current_word}",
            (50, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3,
        )

    y0, dy = 250, 60
    words = sentence_text.strip().split()
    line = ""
    rendered_lines = []

    for word in words:
        text_width = cv2.getTextSize(
            line + word, cv2.FONT_HERSHEY_SIMPLEX, 2, 3
        )[0][0]

        if text_width > screen_width - 100:
            rendered_lines.append(line)
            line = word + " "
        else:
            line += word + " "
    if line:
        rendered_lines.append(line)

    max_visible_lines = (screen_height - y0) // dy
    max_scroll = max(0, len(rendered_lines) - max_visible_lines)

    scroll_offset = max(0, min(max_scroll, scroll_offset))

    start_line = scroll_offset
    visible_lines = rendered_lines[start_line:start_line + max_visible_lines]

    for i, text_line in enumerate(visible_lines):
        y = y0 + i * dy
        cv2.putText(
            sentence_img,
            text_line,
            (50, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (255, 0, 0),
            3,
        )

    cv2.imshow("Accumulated Sentence", sentence_img)

    key = cv2.waitKeyEx(1)

    if key == ord('q'):
        break

    elif key == ord('a') and current_word:
        was_at_bottom = (scroll_offset >= max_scroll)

        confirmed_tokens.append(current_word)
        print(f" Confirmed: {current_word}")

        combined = False
        max_check = min(MAX_COMBINE_LEN, len(confirmed_tokens))
        for n in range(max_check, 1, -1):
            last_tokens = confirmed_tokens[-n:]
            if all(len(t) == 1 for t in last_tokens):
                candidate = ''.join(t.lower() for t in last_tokens)
                if candidate in COMBINE_WORDS:
                    confirmed_tokens = confirmed_tokens[:-n] + [candidate]
                    combined_str = " + ".join(last_tokens)
                    print(f" Combined: {combined_str} -> {candidate}")
                    if os.path.exists(f"audio/{candidate}.mp3"):
                        play_audio_async(candidate)
                    else:
                        speak_sentence_async(candidate)
                    combined = True
                    break
        if not combined:
            play_audio_async(current_word)

        sentence_text = " ".join(confirmed_tokens) + " "
        current_word = ""
        if was_at_bottom:
            scroll_offset = max_scroll
    elif key == ord('b'):
        if confirmed_tokens:
            removed_word = confirmed_tokens.pop()
            sentence_text = " ".join(confirmed_tokens) + " "
            print(f" Removed last word: {removed_word}")
        else:
            words = sentence_text.strip().split()
            if words:
                removed_word = words.pop()
                sentence_text = " ".join(words) + " "
                print(f" Removed last word: {removed_word}")

        scroll_offset = max(0, min(scroll_offset, max_scroll))

    elif key == ord('s'):
        if sentence_text.strip():
            print(f" Repeating full sentence: {sentence_text.strip()}")
            speak_sentence_async(sentence_text.strip())

    elif key in KEY_UP_CODES or key == ord('k'):
        scroll_offset = max(0, scroll_offset - scroll_step)

    elif key in KEY_DOWN_CODES or key == ord('j'):
        scroll_offset = min(max_scroll, scroll_offset + scroll_step)

cap.release()
cv2.destroyAllWindows()
print("\n Program ended.\n")
