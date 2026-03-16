import logging
import os
import shutil
import threading

import cv2
import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.progressbar import ProgressBar
from kivy.uix.textinput import TextInput

from config import TEMP_VIDEO_PATH, TEMP_FRAMES_DIR, DATASET_DIR
from recognize_face import face_encode

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class CameraWidget(Image):
    def __init__(self, capture, fps=30, **kwargs):
        super().__init__(**kwargs)
        self.capture = capture
        self.fps = fps
        self.frame = None
        self._running = True
        self._recording = False
        self.video_writer = None
        self.progress = 0
        self.duration = 10
        self.progressbar = None
        self.record_button = None

        threading.Thread(target=self._capture_loop, daemon=True).start()
        Clock.schedule_interval(self._update_texture, 1.0 / self.fps)

    def _capture_loop(self):
        while self._running:
            ret, frame = self.capture.read()
            if ret:
                frame = cv2.flip(frame, 1)
                self.frame = frame
                if self._recording and self.video_writer:
                    self.video_writer.write(frame)

    def _update_texture(self, dt):
        if self.frame is None:
            return
        buf = cv2.flip(self.frame, 0)
        buf = cv2.cvtColor(buf, cv2.COLOR_BGR2RGB)
        texture = Texture.create(size=(buf.shape[1], buf.shape[0]), colorfmt="rgb")
        texture.blit_buffer(buf.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        self.texture = texture

    def start_recording(self, duration=10):
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        fps = int(self.capture.get(cv2.CAP_PROP_FPS)) or 30

        self.video_writer = cv2.VideoWriter(
            str(TEMP_VIDEO_PATH), cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height)
        )
        self._recording = True
        self.progress = 0
        self.duration = duration

        if self.record_button:
            self.record_button.disabled = True

        Clock.schedule_interval(self._update_progress, 0.1)
        Clock.schedule_once(self._stop_recording, duration)
        logger.info("Началась запись видео (%d сек)...", duration)

    def _extract_frames(self, video_path, output_folder, frame_count):
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = min(frame_count, total_frames)

        os.makedirs(output_folder, exist_ok=True)
        indexes = np.linspace(0, total_frames - 1, frame_count, dtype=int)

        for i, frame_idx in enumerate(indexes):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                cv2.imwrite(os.path.join(output_folder, f"frame_{i:03d}.jpg"), frame)

        cap.release()
        logger.info("Сохранено %d кадров в '%s'", frame_count, output_folder)

    def _update_progress(self, dt):
        self.progress += dt
        if self.progressbar:
            self.progressbar.value = min((self.progress / self.duration) * 100, 100)
        if self.progress >= self.duration:
            return False

    def _stop_recording(self, *args):
        self._recording = False
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        if self.progressbar:
            self.progressbar.value = 0
        if self.record_button:
            self.record_button.disabled = False

        logger.info("Запись завершена.")
        self._extract_frames(TEMP_VIDEO_PATH, str(TEMP_FRAMES_DIR), 100)
        self._show_rename_popup(str(TEMP_FRAMES_DIR))

    def stop(self):
        self._running = False
        self._stop_recording()

    def _show_rename_popup(self, folder_path):
        layout = BoxLayout(orientation="vertical", padding=20, spacing=20)
        layout.add_widget(Label(text="Введите имя пользователя:", font_size=16, size_hint_y=None, height=30))

        input_field = TextInput(
            hint_text="например: Ivanov",
            multiline=False,
            font_size=16,
            size_hint_y=None,
            height=40,
        )
        layout.add_widget(input_field)

        def on_save(instance):
            name = input_field.text.strip()
            if not name:
                return
            dest = os.path.join(str(DATASET_DIR), name)
            try:
                if os.path.exists(dest):
                    shutil.rmtree(dest)
                shutil.move(folder_path, dest)
                logger.info("Сохранено как '%s'", dest)
                threading.Thread(target=face_encode, daemon=True).start()
                popup.dismiss()
            except Exception as e:
                logger.error("Ошибка сохранения: %s", e)

        def on_cancel(instance):
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path)
            logger.info("Отменено, кадры удалены.")
            popup.dismiss()

        save_btn = Button(
            text="Сохранить", size_hint_y=None, height=45,
            background_normal="", background_color=(0.3, 0.8, 0.3, 1),
        )
        save_btn.bind(on_press=on_save)
        layout.add_widget(save_btn)

        cancel_btn = Button(
            text="Отмена", size_hint_y=None, height=45,
            background_normal="", background_color=(0.8, 0.3, 0.3, 1),
        )
        cancel_btn.bind(on_press=on_cancel)
        layout.add_widget(cancel_btn)

        popup = Popup(
            title="📁 Сохранить пользователя",
            content=layout,
            size_hint=(0.8, 0.5),
            auto_dismiss=False,
        )
        popup.open()


class CameraApp(App):
    def build(self):
        self.title = "PC Guard — Добавить пользователя"
        self.capture = cv2.VideoCapture(0)
        self.camera_widget = CameraWidget(self.capture)

        root = BoxLayout(orientation="vertical")
        root.add_widget(self.camera_widget)

        controls = BoxLayout(orientation="vertical", size_hint_y=0.2)
        progress = ProgressBar(max=100, value=0, size_hint_y=0.3)
        self.camera_widget.progressbar = progress
        controls.add_widget(progress)

        btn = Button(text="Добавить пользователя", size_hint_y=0.7)
        btn.bind(on_press=lambda _: self.camera_widget.start_recording(duration=10))
        self.camera_widget.record_button = btn
        controls.add_widget(btn)

        root.add_widget(controls)
        return root

    def on_stop(self):
        self.camera_widget.stop()
        self.capture.release()


if __name__ == "__main__":
    CameraApp().run()