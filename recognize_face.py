import logging
import pickle
from pathlib import Path

import cv2
import face_recognition
from imutils import paths

from config import DATASET_DIR, FACE_ENCODINGS_PATH

logger = logging.getLogger(__name__)


def face_encode(dataset_dir: Path = DATASET_DIR, output_path: Path = FACE_ENCODINGS_PATH) -> None:
    image_paths = list(paths.list_images(str(dataset_dir)))
    if not image_paths:
        logger.warning("Нет изображений в %s", dataset_dir)
        return

    known_encodings = []
    known_names = []

    for i, image_path in enumerate(image_paths):
        name = Path(image_path).parent.name
        logger.info("[%d/%d] Обработка %s — %s", i + 1, len(image_paths), name, image_path)

        image = cv2.imread(image_path)
        if image is None:
            logger.warning("Не удалось загрузить %s", image_path)
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, boxes)

        for encoding in encodings:
            known_encodings.append(encoding)
            known_names.append(name)

    data = {"encodings": known_encodings, "names": known_names}
    with open(output_path, "wb") as f:
        pickle.dump(data, f)

    logger.info("Сохранено %d эмбеддингов в %s", len(known_encodings), output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    face_encode()