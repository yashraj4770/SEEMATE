import speech_recognition as sr
from gtts import gTTS
import pygame
import cv2
import face_recognition
import os
import numpy as np
import time
from datetime import datetime, date
from num2words import num2words
import detect
import requests
import threading
import queue
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import traceback

# --- Initialize Pygame for Audio ---
pygame.mixer.init()

# --- Initialize BLIP-2 Model ---
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def speak(text):
    try:
        tts = gTTS(text=text, lang='en')
        tts.save("response.mp3")
        pygame.mixer.music.load("response.mp3")
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        pygame.mixer.music.unload()
        os.remove("response.mp3")
    except Exception as e:
        print(f"TTS Error: {e}")

# --- Face Recognition Setup ---
path = "known_faces"
images = []
classNames = []

def is_image_file(filename):
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    return os.path.splitext(filename)[1].lower() in valid_exts

def load_known_faces():
    global images, classNames, encodeListKnown
    images = []
    classNames = []
    encodeListKnown = []

    for person_dir in os.listdir(path):
        person_path = os.path.join(path, person_dir)
        if os.path.isdir(person_path):
            for img_file in os.listdir(person_path):
                if is_image_file(img_file):
                    img = cv2.imread(os.path.join(person_path, img_file))
                    if img is not None:
                        images.append(img)
                        classNames.append(person_dir)
    encodeListKnown = findEncodings(images)
    print("Encoding completed")

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if len(encodes) > 0:
            encodeList.append(encodes[0])
        else:
            print("Warning: No face found in one of the images.")
    return encodeList

load_known_faces()

# --- ESP32-CAM Configuration ---
ESP32_URL = "http://192.168.85.164/capture"
frame_queue = queue.Queue(maxsize=3)
stop_camera = False
last_valid_frame = None

def camera_thread():
    global frame_queue, stop_camera, last_valid_frame
    while not stop_camera:
        try:
            with requests.get(ESP32_URL, stream=True, timeout=2) as response:
                response.raise_for_status()
                img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    last_valid_frame = img
                    if frame_queue.full():
                        frame_queue.get()
                    frame_queue.put(img)
                else:
                    if last_valid_frame is not None:
                        if frame_queue.full():
                            frame_queue.get()
                        frame_queue.put(last_valid_frame.copy())
        except Exception as e:
            print(f"Camera Error: {str(e)[:50]}...")
            if last_valid_frame is not None:
                if frame_queue.full():
                    frame_queue.get()
                frame_queue.put(last_valid_frame.copy())
        time.sleep(0.1)

cam_thread = threading.Thread(target=camera_thread)
cam_thread.daemon = True
cam_thread.start()

def describe_scene(frame):
    try:
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(pil_image, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=30)
        return processor.decode(out[0], skip_special_tokens=True).strip()
    except Exception as e:
        print(f"Scene description error: {e}")
        return "a scene I can't describe"

def sanitize_name(name):
    return name.strip().lower().replace(" ", "_")

def save_new_face(name, frame):
    sanitized = sanitize_name(name)
    person_dir = os.path.join(path, sanitized)

    if os.path.exists(person_dir):
        speak(f"{name} is already registered")
        return False

    os.makedirs(person_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{sanitized}_{timestamp}.jpg"

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb)

    if not face_locations:
        speak("No face detected, please look at the camera")
        return False

    top, right, bottom, left = face_locations[0]
    face_img = frame[top:bottom, left:right]
    save_path = os.path.join(person_dir, filename)
    cv2.imwrite(save_path, face_img)

    global encodeListKnown, classNames, images
    img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    encoding = face_recognition.face_encodings(img)

    if encoding and len(encoding) > 0:
        encodeListKnown.append(encoding[0])
        classNames.append(sanitized)
        images.append(img)
        load_known_faces()
        speak(f"Successfully registered {name}")
        return True
    else:
        speak("Face registration failed, please try again")
        return False

# --- Main Loop ---
while True:
    try:
        frame = None
        if not frame_queue.empty():
            frame = frame_queue.get()
            cv2.imshow("ESP32-CAM Live Feed", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            print("Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=3, phrase_time_limit=4)

        try:
            res = recognizer.recognize_google(audio).lower()
            print(f"Command: {res}")

            if any(keyword in res for keyword in ['lena','hello', 'leena', 'lina', 'nancy']):
                speak("Yes, how can I help you?")

            elif 'my name is' in res:
                name = res.split('my name is')[-1].strip()
                if name and frame is not None:
                    save_new_face(name, frame)
                else:
                    speak("Please state your name clearly")

            elif 'time' in res:
                now = datetime.now()
                hour = num2words(int(now.strftime("%I")))
                minute = num2words(int(now.strftime("%M")))
                speak(f"It's {hour} {minute} {now.strftime('%p')}")

            elif 'date' in res or "today's" in res:
                speak(date.today().strftime("%B %d, %Y"))

            elif 'read' in res or 'text' in res:
                if frame is None:
                    speak("Camera not ready")
                    continue
                cv2.imwrite("temp_ocr.png", frame)
                try:
                    import easyocr
                    reader = easyocr.Reader(['en'])
                    result = reader.readtext(frame)
                    if result:
                        speak(f"Text says: {result[0][1]}")
                    else:
                        speak("No text found")
                except Exception as e:
                    speak("Text detection failed")
                    print(f"OCR Error: {e}")

            elif 'who' in res or 'person' in res:
                if frame is None:
                    speak("Camera not ready")
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_locations = face_recognition.face_locations(rgb)

                if not face_locations:
                    speak("No faces found")
                    continue

                encodesCurFrame = face_recognition.face_encodings(rgb, face_locations)

                if not encodesCurFrame or len(encodeListKnown) == 0:
                    speak("No faces found or known faces not loaded")
                    continue

                try:
                    for encodeFace, faceLoc in zip(encodesCurFrame, face_locations):
                        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                        matchIndex = np.argmin(faceDis)
                        if faceDis[matchIndex] < 0.5:
                            name = classNames[matchIndex].replace('_', ' ').title()
                            speak(f"{name} detected")
                        else:
                            speak("Unknown person")
                except ValueError as ve:
                    print(f"ValueError: {ve}")
                    speak("Error during face comparison.")
                except Exception as e:
                    print(f"Error during face recognition: {e}")
                    speak("Face recognition failed.")

            elif 'objects' in res:
                if frame is None:
                    speak("Camera not ready")
                    continue
                objects = detect.ans(frame)
                speak(f"I see {objects}")

            elif any(phrase in res for phrase in ['describe scene', 'what do you see', 'explain scene']):
                if frame is not None:
                    speak("Analyzing the scene, please wait")
                    description = describe_scene(frame)
                    print("Scene description:", description)
                    speak(f"I see {description}")
                else:
                    speak("Camera not ready")

        except sr.UnknownValueError:
            print("Could not understand audio")
        except sr.RequestError as e:
            print(f"Speech Recognition error: {e}")

    except KeyboardInterrupt:
        break
    except Exception as e:
        print(f"Main Error: {e}")

stop_camera = True
cam_thread.join()
cv2.destroyAllWindows()
pygame.mixer.quit()
