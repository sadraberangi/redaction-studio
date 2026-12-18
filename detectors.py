from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODELS = Path(__file__).with_name('models')
CATEGORIES = {
    'face': 'Faces',
    'plate': 'License plates',
    'text': 'Visible text',
    'finger': 'Fingertips',
}
FINGERS = ((4, 3), (8, 7), (12, 11), (16, 15), (20, 19))


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def cover(cls, left, top, right, bottom, padding=0):
        horizontal = max(3, (right - left) * padding)
        vertical = max(3, (bottom - top) * padding)
        return cls(floor(left - horizontal), floor(top - vertical),
                   ceil(right + horizontal), ceil(bottom + vertical))

    def paint(self, image):
        height, width = image.shape[:2]
        left, top = max(0, self.left), max(0, self.top)
        right, bottom = min(width, self.right), min(height, self.bottom)
        if right > left and bottom > top:
            image[top:bottom, left:right] = 0

    def without(self, other):
        left, top = max(self.left, other.left), max(self.top, other.top)
        right, bottom = min(self.right, other.right), min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return (self,)
        slices = (Box(self.left, self.top, self.right, top), Box(self.left, bottom, self.right, self.bottom),
                  Box(self.left, top, left, bottom), Box(right, top, self.right, bottom))
        return tuple(box for box in slices if box.left < box.right and box.top < box.bottom)


def reduce_image(image, limit):
    height, width = image.shape[:2]
    scale = min(1.0, limit / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    reduced = image if size == (width, height) else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return reduced, width / size[0], height / size[1]


def model_session(filename):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession((MODELS / filename).read_bytes(), options, providers=['CPUExecutionProvider'])


class Faces:
    def __init__(self):
        buffer = np.frombuffer((MODELS / 'face.onnx').read_bytes(), np.uint8)
        self.net = cv2.FaceDetectorYN.create('onnx', buffer, np.empty(0, np.uint8), (320, 320), 0.65, 0.3)

    def __call__(self, image):
        small, fx, fy = reduce_image(image, 1280)
        height, width = small.shape[:2]
        if min(width, height) < 32:
            small = cv2.copyMakeBorder(small, 0, max(0, 32 - height), 0, max(0, 32 - width), cv2.BORDER_CONSTANT)
        self.net.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.net.detect(small)
        if faces is None:
            return []
        return [Box.cover(x * fx, y * fy, (x + w) * fx, (y + h) * fy, 0.23)
                for x, y, w, h in faces[:, :4]]


class Plates:
    """Decode the OpenCV Zoo LPD YuNet anchors and the four plate corners."""

    def __init__(self):
        self.net = model_session('plate.onnx')
        self.input = self.net.get_inputs()[0].name
        self.width, self.height = 320, 240
        anchors = []
        for stride, sizes in zip((8, 16, 32, 64), ((10, 16, 24), (32, 48), (64, 96), (128, 192, 256))):
            for row in range(((self.height + 1) // 2) // (stride // 2)):
                for col in range(((self.width + 1) // 2) // (stride // 2)):
                    anchors.extend(((col + 0.5) * stride, (row + 0.5) * stride, side) for side in sizes)
        anchors = np.asarray(anchors, dtype=np.float32)
        self.centers = anchors[:, None, :2]
        self.sizes = anchors[:, None, 2:3]

    def __call__(self, image):
        frame_height, frame_width = image.shape[:2]
        resized = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(resized)
        loc, classes, quality = (value.reshape(-1, value.shape[-1]) for value in
                                 self.net.run(['loc', 'conf', 'iou'], {self.input: blob}))
        scores = np.sqrt(np.clip(classes[:, 1], 0, 1) * np.clip(quality[:, 0], 0, 1))
        selected = scores >= 0.40
        corners = self.centers[selected] + loc[selected][:, [4, 5, 6, 7, 10, 11, 12, 13]].reshape(-1, 4, 2) * self.sizes[selected] * 0.1
        if not len(corners):
            return []
        starts = corners.min(axis=1)
        ends = corners.max(axis=1)
        rects = np.concatenate((starts, ends - starts), axis=1)
        kept = cv2.dnn.NMSBoxes(rects.tolist(), scores[selected].tolist(), 0.399, 0.35)
        fx, fy = frame_width / self.width, frame_height / self.height
        return [Box.cover(starts[i, 0] * fx, starts[i, 1] * fy, ends[i, 0] * fx, ends[i, 1] * fy, 0.22)
                for i in np.asarray(kept, dtype=int).reshape(-1)]


class Text:
    """Locate text blocks with PP-OCR's detector without transcribing them."""

    def __init__(self):
        self.net = model_session('text.onnx')
        self.input = self.net.get_inputs()[0].name
        self.mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        self.std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

    def __call__(self, image):
        small, _, _ = reduce_image(image, 1280)
        height, width = small.shape[:2]
        size = (max(32, round(width / 32) * 32), max(32, round(height / 32) * 32))
        resized = cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        confidence = self.net.run(None, {self.input: tensor})[0].squeeze()
        bitmap = (confidence >= 0.28).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        fx, fy = image.shape[1] / bitmap.shape[1], image.shape[0] / bitmap.shape[0]
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < 3 or cv2.contourArea(contour) < 8:
                continue
            region = confidence[y:y + h, x:x + w]
            shape = np.zeros(region.shape, dtype=np.uint8)
            cv2.fillPoly(shape, [contour - (x, y)], 1)
            if cv2.mean(region, mask=shape)[0] < 0.45:
                continue
            margin = max(4, round(0.65 * min(w * fx, h * fy)))
            boxes.append(Box(floor(x * fx) - margin, floor(y * fy) - margin,
                             ceil((x + w) * fx) + margin, ceil((y + h) * fy) + margin))
        return boxes


class Fingertips:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=(MODELS / 'hand.task').read_bytes()),
            num_hands=8, min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.35,
        )
        self.model = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def __call__(self, image):
        height, width = image.shape[:2]
        small, _, _ = reduce_image(image, 1152)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        results = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        boxes = []
        for hand in results.hand_landmarks:
            points = np.asarray([(point.x * width, point.y * height) for point in hand])
            palm = np.linalg.norm(points[5] - points[17])
            for tip, joint in FINGERS:
                segment = np.linalg.norm(points[tip] - points[joint])
                margin = max(5, 0.65 * segment, 0.19 * palm)
                left, top = np.minimum(points[tip], points[joint]) - margin
                right, bottom = np.maximum(points[tip], points[joint]) + margin
                boxes.append(Box(floor(left), floor(top), ceil(right), ceil(bottom)))
        return boxes

    def close(self):
        self.model.close()


class Detectors:
    def __init__(self):
        self.models = {}

    def prepare(self, categories):
        factories = {'face': Faces, 'plate': Plates, 'text': Text, 'finger': Fingertips}
        required = (*categories, 'plate') if 'text' in categories and 'plate' not in categories else categories
        for category in required:
            if category not in self.models:
                try:
                    self.models[category] = factories[category]()
                except Exception as error:
                    raise RuntimeError(f'{CATEGORIES[category]} detector could not start: {error}') from error

    def detect(self, image, categories):
        return {key: self.models[key](image) for key in categories}

    def protected_plates(self, image, categories):
        if 'text' in categories and 'plate' not in categories:
            return self.models['plate'](image)
        return []

    def close(self):
        for model in self.models.values():
            if isinstance(model, Fingertips):
                model.close()
