import logging
import os
import pickle
import platform
import sqlite3
import time
from collections import Counter
from threading import Thread, Lock, Event

import cv2
import face_recognition
import pyaudio
import pyautogui
import requests
import torch
import firebase_admin
from firebase_admin import credentials, firestore
import numpy as np
from silero_vad import load_silero_vad, get_speech_timestamps

from config import (
    TELEGRAM_TOKEN, FIREBASE_CRED_PATH, DATABASE_PATH,
    FACE_ENCODINGS_PATH, HAAR_CASCADE_PATH,
    TEMP_IMAGE_PATH, TEMP_UNKNOWN_PATH, TEMP_SCREENSHOT_PATH,
    FACE_DETECT_SCALE, FACE_DETECT_MIN_NEIGHBORS, FACE_DETECT_MIN_SIZE,
    CAMERA_INDEX, CAPTURE_INTERVAL, RECOGNITION_INTERVAL, FIRESTORE_POLL_INTERVAL,
    VOICE_SAMPLE_RATE, VOICE_FRAME_DURATION_MS, VOICE_AGGRESSIVENESS, VOICE_TRIGGER_FRAMES,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self._base = f"https://api.telegram.org/bot{token}"

    def send_message(self, text: str) -> None:
        try:
            requests.post(f"{self._base}/sendMessage", data={"chat_id": self.chat_id, "text": text}, timeout=10)
        except Exception as e:
            logger.error("Ошибка отправки сообщения: %s", e)

    def send_photo(self, path: str) -> None:
        try:
            with open(path, "rb") as f:
                requests.post(f"{self._base}/sendPhoto", data={"chat_id": self.chat_id}, files={"photo": f}, timeout=15)
        except Exception as e:
            logger.error("Ошибка отправки фото: %s", e)


class CameraCapture:
    def __init__(self, camera_index: int = CAMERA_INDEX):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Не удалось открыть камеру {camera_index}")
        self._lock = Lock()
        self._frame = None
        self._running = Event()
        self._running.set()
        self._thread = Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        while self._running.is_set():
            ret, frame = self.cap.read()
            if ret:
                with self._lock:
                    self._frame = frame

    def get_frame(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def save_snapshot(self, path: str) -> None:
        frame = self.get_frame()
        if frame is not None:
            cv2.imwrite(path, frame)

    def release(self) -> None:
        self._running.clear()
        self._thread.join(timeout=2)
        self.cap.release()


class FaceRecognizer:
    def __init__(self, encodings_path: str, cascade_path: str):
        with open(encodings_path, "rb") as f:
            self._data = pickle.load(f)
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Не удалось загрузить каскад: {cascade_path}")

    def recognize(self, frame) -> tuple[list, list]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=FACE_DETECT_SCALE,
            minNeighbors=FACE_DETECT_MIN_NEIGHBORS,
            minSize=FACE_DETECT_MIN_SIZE,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)
        names = []

        for encoding in encodings:
            matches = face_recognition.compare_faces(self._data["encodings"], encoding)
            name = "Unknown"
            if True in matches:
                matched_idxs = [i for i, b in enumerate(matches) if b]
                counts = Counter(self._data["names"][i] for i in matched_idxs)
                name = counts.most_common(1)[0][0]
            names.append(name)

        return list(faces), names

    @staticmethod
    def draw_labels(frame, faces, names):
        annotated = frame.copy()
        for (x, y, w, h), name in zip(faces, names):
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(annotated, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        return annotated


class VoiceDetector:
    def __init__(self, sample_rate: int = VOICE_SAMPLE_RATE,
                 frame_duration_ms: int = VOICE_FRAME_DURATION_MS,
                 aggressiveness: int = VOICE_AGGRESSIVENESS,
                 trigger_frames: int = VOICE_TRIGGER_FRAMES):
        self._sample_rate = sample_rate if sample_rate in (8000, 16000) else 16000
        self._frame_duration_ms = frame_duration_ms
        self._frame_size = 512  # Required by silero-vad (32ms at 16000Hz)
        self._trigger_frames = max(3, trigger_frames)
        self._silero_threshold = 0.65
        self._min_speech_ms = 500
        self._analysis_window_frames = max(self._trigger_frames, 20)
        self._min_speech_ratio = 0.4
        self._cooldown_sec = 4.0
        self._last_trigger_ts = 0.0
        self._speech_history = []
        self._model = load_silero_vad()
        self._running = Event()
        self._voice_detected = Event()
        self._thread = None

    def start(self) -> None:
        self._running.set()
        self._thread = Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        logger.info("Детекция голоса запущена")

    def stop(self) -> None:
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=2)

    def is_voice_detected(self) -> bool:
        if self._voice_detected.is_set():
            self._voice_detected.clear()
            return True
        return False

    def _listen_loop(self) -> None:
        audio = pyaudio.PyAudio()
        try:
            stream = audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self._sample_rate,
                input=True,
                frames_per_buffer=self._frame_size,
            )
        except Exception as e:
            logger.error("Не удалось открыть микрофон: %s", e)
            audio.terminate()
            return

        consecutive_speech = 0
        try:
            while self._running.is_set():
                data = stream.read(self._frame_size, exception_on_overflow=False)
                is_speech = self._is_human_speech(data)
                self._speech_history.append(1 if is_speech else 0)
                if len(self._speech_history) > self._analysis_window_frames:
                    self._speech_history.pop(0)

                if is_speech:
                    consecutive_speech += 1
                else:
                    consecutive_speech = max(0, consecutive_speech - 1)

                now = time.time()
                speech_ratio = (sum(self._speech_history) / len(self._speech_history)) if self._speech_history else 0.0
                cooldown_ok = (now - self._last_trigger_ts) >= self._cooldown_sec

                if (
                    cooldown_ok
                    and consecutive_speech >= self._trigger_frames
                    and speech_ratio >= self._min_speech_ratio
                ):
                    self._voice_detected.set()
                    self._last_trigger_ts = now
                    consecutive_speech = 0
                    self._speech_history.clear()
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()

    def _is_human_speech(self, pcm_data: bytes) -> bool:
        if not pcm_data:
            return False

       # writable copy, чтобы не было warning от torch.frombuffer
        audio_np = np.frombuffer(pcm_data, dtype=np.int16).copy()
        if audio_np.size == 0:
            return False

        audio_tensor = torch.from_numpy(audio_np).to(torch.float32) / 32768.0

        if len(audio_tensor) < 512:
            return False

        try:
            # model is able to process exactly 512 samples
            confidence = self._model(audio_tensor, self._sample_rate).item()
            return confidence > self._silero_threshold
        except Exception as e:
            return False


class FirestoreListener:
    def __init__(self, db, chat_id: str):
        self._db = db
        self._chat_id = chat_id
        self._query = db.collection("users").where(filter=firestore.FieldFilter("tg_token", "==", chat_id))
        self.super_flag = False
        self.eye_flag = False
        self.voice_flag = False

    def poll(self, notifier: TelegramNotifier, camera: CameraCapture) -> None:
        try:
            docs = self._query.stream()
        except Exception as e:
            logger.error("Ошибка Firestore: %s", e)
            return

        for doc in docs:
            ref = self._db.collection("users").document(doc.id)
            data = doc.to_dict() or {}

            self.super_flag = data.get("super_flag", False)
            self.eye_flag = data.get("eye_flag", False)
            self.voice_flag = data.get("voice_flag", False)

            if data.get("off_flag"):
                ref.update({"off_flag": False})
                self._suspend_pc()

            if data.get("photo_flag"):
                ref.update({"photo_flag": False})
                camera.save_snapshot(str(TEMP_IMAGE_PATH))
                notifier.send_photo(str(TEMP_IMAGE_PATH))

            if data.get("screenshot_flag"):
                ref.update({"screenshot_flag": False})
                try:
                    pyautogui.screenshot().convert("RGB").save(str(TEMP_SCREENSHOT_PATH))
                    notifier.send_photo(str(TEMP_SCREENSHOT_PATH))
                except Exception as e:
                    notifier.send_message(f"Ошибка скриншота: {e}")

    @staticmethod
    def _suspend_pc() -> None:
        system = platform.system()
        if system == "Windows":
            os.system("rundll32.exe powrprof.dll,SetSuspendState 0,1,0")
        elif system == "Darwin":
            os.system("pmset sleepnow")
        else:
            os.system("systemctl suspend")


class PCGuardMonitor:
    def __init__(self):
        conn = sqlite3.connect(str(DATABASE_PATH))
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM Users")
        users = cursor.fetchall()
        conn.close()

        if not users:
            raise RuntimeError("Нет пользователей в базе данных")

        chat_id = users[0][2]
        app_id = users[0][3]

        cred = credentials.Certificate(str(FIREBASE_CRED_PATH))
        firebase_admin.initialize_app(cred)
        db = firestore.client()

        self.notifier = TelegramNotifier(TELEGRAM_TOKEN, chat_id)
        self.camera = CameraCapture(CAMERA_INDEX)
        self.recognizer = FaceRecognizer(str(FACE_ENCODINGS_PATH), str(HAAR_CASCADE_PATH))
        self.voice_detector = VoiceDetector()
        self.firestore_listener = FirestoreListener(db, chat_id)
        self.app_id = app_id
        self._db = db

    def start(self) -> None:
        self.voice_detector.start()

        Thread(target=self._recognition_loop, daemon=True).start()
        Thread(target=self._firestore_loop, daemon=True).start()
        Thread(target=self._voice_loop, daemon=True).start()

        logger.info("Мониторинг запущен. Нажмите 'q' для выхода.")
        self._display_loop()

    def _recognition_loop(self) -> None:
        cycle = 0
        while True:
            cycle += 1
            time.sleep(RECOGNITION_INTERVAL)

            frame = self.camera.get_frame()
            if frame is None:
                continue

            faces, names = self.recognizer.recognize(frame)
            if not names:
                continue

            annotated = FaceRecognizer.draw_labels(frame, faces, names)
            cv2.imwrite(str(TEMP_UNKNOWN_PATH), annotated)

            if "Unknown" in names and self.firestore_listener.super_flag:
                self.notifier.send_message("🚨 Компьютер экстренно заблокирован")
                self.notifier.send_photo(str(TEMP_UNKNOWN_PATH))
                ref = self._db.collection("users").document(self.app_id)
                ref.update({"super_flag": False})
                FirestoreListener._suspend_pc()

            if cycle >= 2 and self.firestore_listener.eye_flag:
                cycle = 0
                if "Unknown" in names:
                    self.notifier.send_photo(str(TEMP_UNKNOWN_PATH))
                names_str = ", ".join(names)
                self.notifier.send_message(f"👁 Объекты в поле зрения: {names_str}")

    def _firestore_loop(self) -> None:
        while True:
            time.sleep(FIRESTORE_POLL_INTERVAL)
            self.firestore_listener.poll(self.notifier, self.camera)

    def _voice_loop(self) -> None:
        while True:
            time.sleep(0.5)
            if self.voice_detector.is_voice_detected() and self.firestore_listener.voice_flag:
                logger.info("Обнаружена человеческая речь")
                self.notifier.send_message("Обнаружена человеческая речь рядом с ПК!")
                self.camera.save_snapshot(str(TEMP_IMAGE_PATH))
                self.notifier.send_photo(str(TEMP_IMAGE_PATH))
                time.sleep(5)

    def _display_loop(self) -> None:
        while True:
            frame = self.camera.get_frame()
            if frame is not None:
                cv2.imshow("PC Guard — Monitor", frame)
            if cv2.waitKey(13) & 0xFF == ord("q"):
                break
        self.camera.release()
        self.voice_detector.stop()
        cv2.destroyAllWindows()
        logger.info("Мониторинг завершён.")


if __name__ == "__main__":
    monitor = PCGuardMonitor()
    monitor.start()
