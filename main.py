# main.py
import os
import time
from speech_recognition.vosk_recognizer import VoskRecognizer
from llm.ollama_client import OllamaClient
from esp32_interface.esp32_stream import get_frame_from_esp32
from vision.ocr import ocr_image
from vision.face_recognition import load_known_faces, recognize_faces
from vision.object_detection import detect_objects
from tts.tts_engine import TTSEngine
from utils.config import *
print(f"Final model path: {os.path.abspath(VOSK_MODEL_PATH)}")
print(f"Path exists: {os.path.exists(VOSK_MODEL_PATH)}")

def contains_any_phrase(text, phrases):
    """
    Check if any phrase from the list 'phrases' is present in 'text'.
    """
    text = text.lower()
    return any(phrase in text for phrase in phrases)

def main():
    tts = TTSEngine()
    vosk_recognizer = VoskRecognizer(VOSK_MODEL_PATH)
    ollama = OllamaClient(OLLAMA_MODEL)
    known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)

    assistant_active = False
    tts.speak("AI assistant initialized. Say the wake word to activate me.")

    for text in vosk_recognizer.listen():
        print(f"Recognized: {text}")

        # Wake word detection to activate assistant
        if not assistant_active:
            if contains_any_phrase(text, WAKE_WORDS):
                assistant_active = True
                tts.speak("Yes, how can I help you?")
            else:
                # Ignore all commands until wake word is spoken
                continue
        else:
            # Assistant is active, process commands

            # Deactivation commands
            if "exit" in text or "stop" in text or "thank you" in text:
                tts.speak("Goodbye! Deactivating assistant.")
                assistant_active = False
                continue

            # Simple commands
            if text in SIMPLE_COMMANDS:
                if text == "hello":
                    tts.speak("Hello! How can I assist you?")
                elif text == "time":
                    tts.speak(time.strftime("The time is %I:%M %p"))
                elif text == "date":
                    tts.speak(time.strftime("Today is %B %d, %Y"))
                elif text == "exit":
                    tts.speak("Goodbye! Deactivating assistant.")
                    assistant_active = False
                continue

            # Face recognition commands
            if contains_any_phrase(text, COMMAND_KEYWORDS["face_recognition"]):
                frame = get_frame_from_esp32(ESP32_STREAM_URL)
                if frame is not None:
                    names = recognize_faces(frame, known_encodings, known_names)
                    if names:
                        tts.speak("I see " + ", ".join(names))
                    else:
                        tts.speak("I do not recognize anyone in front of you.")
                else:
                    tts.speak("Unable to get image from camera.")
                continue

            # Scene description commands
            if contains_any_phrase(text, COMMAND_KEYWORDS["scene_description"]):
                frame = get_frame_from_esp32(ESP32_STREAM_URL)
                if frame is not None:
                    description = detect_objects(frame)
                    tts.speak(description)
                else:
                    tts.speak("Unable to get image from camera.")
                continue

            # OCR read commands
            if contains_any_phrase(text, COMMAND_KEYWORDS["ocr_read"]):
                frame = get_frame_from_esp32(ESP32_STREAM_URL)
                if frame is not None:
                    text_extracted = ocr_image(frame)
                    tts.speak(text_extracted)
                else:
                    tts.speak("Unable to get image from camera.")
                continue

            # Summarization commands
            if contains_any_phrase(text, COMMAND_KEYWORDS["summarize"]):
                frame = get_frame_from_esp32(ESP32_STREAM_URL)
                if frame is not None:
                    text_extracted = ocr_image(frame)
                    if text_extracted.strip():
                        summary = ollama.query(f"Summarize the following text:\n{text_extracted}")
                        tts.speak(summary)
                    else:
                        tts.speak("I could not find any text to summarize.")
                else:
                    tts.speak("Unable to get image from camera.")
                continue

            # If none of the above, treat as general query for Ollama
            response = ollama.query(text)
            tts.speak(response)

if __name__ == "__main__":
    main()
