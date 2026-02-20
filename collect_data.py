import cv2
import mediapipe as mp
import os
import csv

if not os.path.exists("dataset"):
    os.makedirs("dataset")

label = input("Enter the gesture label (e.g., A, B, Hello): ")
samples = int(input("How many samples to collect? "))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
collected = 0

csv_path = f"dataset/{label}.csv"
csv_file = open(csv_path, "w", newline="")
csv_writer = csv.writer(csv_file)

print("\n Starting collection — show the gesture in front of the camera.")
print("Press 'q' to quit early.\n")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            csv_writer.writerow(landmarks)
            collected += 1

    cv2.putText(
        frame,
        f"Collected: {collected}/{samples}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Collecting Gesture Data", frame)

    if (cv2.waitKey(1) & 0xFF == ord('q')) or (collected >= samples):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()

print(f"\n Collection complete! Data saved to {csv_path}\n")
