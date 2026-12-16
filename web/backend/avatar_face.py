"""Frontal face bounds shared by the portrait upload and the renderer."""
import cv2


def face_box(frame):
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(48, 48))
    if len(faces) != 1:
        raise ValueError("Нужно одно лицо анфас. Выберите более крупное фото.")
    x, y, w, h = map(int, faces[0])
    return x, y, min(frame.shape[1], x+w), min(frame.shape[0], y+h+int(h*.12))
