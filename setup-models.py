"""Download the model files for a source checkout of Redaction Studio."""

from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import hashlib
import json
import shutil


ROOT = Path(__file__).with_name('models')
OPENCV = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
WHISPER = 'https://huggingface.co/Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/'
PERSIAN = 'https://huggingface.co/alifthi/persian-TTS/resolve/6187d7638c4f22ec8b1ab79a07f7f369ffd94661/onnx/'
ENGLISH = 'https://huggingface.co/rhasspy/piper-voices/resolve/58a8b9408e89ae616f72cdef2df05ebce43aa58d/en/en_US/ljspeech/medium/'
DOWNLOADS = {
    'face.onnx': OPENCV + 'face_detection_yunet/face_detection_yunet_2023mar.onnx',
    'plate.onnx': OPENCV + 'license_plate_detection_yunet/license_plate_detection_lpd_yunet_2023mar.onnx',
    'hand.task': 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    **{f'speech/whisper-base/{name}': WHISPER + name for name in ('config.json', 'tokenizer.json', 'vocabulary.txt', 'model.bin')},
    **{f'speech/fa/{name}': PERSIAN + name for name in ('model.onnx', 'model.onnx.json')},
    **{f'speech/en/{name}': ENGLISH + 'en_US-ljspeech-medium.' + name.removeprefix('model.')
       for name in ('model.onnx', 'model.onnx.json')},
}


def open_url(url):
    return urlopen(Request(url, headers={'User-Agent': 'Redaction-Studio-Model-Setup/2'}), timeout=90)


def valid(file, expected):
    if not file.is_file():
        return False
    digest = hashlib.sha256()
    with file.open('rb') as binary:
        for data in iter(lambda: binary.read(1 << 20), b''):
            digest.update(data)
    return digest.hexdigest() == expected


def download_text_model(destination):
    with open_url('https://pypi.org/pypi/rapidocr-onnxruntime/1.4.4/json') as response:
        metadata = json.load(response)
    wheel = next(item['url'] for item in metadata['urls'] if item['filename'].endswith('.whl'))
    with open_url(wheel) as response, ZipFile(BytesIO(response.read())) as archive:
        with archive.open('rapidocr_onnxruntime/models/ch_PP-OCRv4_det_infer.onnx') as model:
            shutil.copyfileobj(model, destination)


def main():
    manifest = json.loads(Path(__file__).with_name('model-checksums.json').read_text(encoding='utf-8'))
    for name in [*DOWNLOADS, 'text.onnx']:
        path = ROOT / name
        if valid(path, manifest[name]):
            continue
        print(f'Downloading {name}', flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + '.partial')
        try:
            with partial.open('wb') as binary:
                if name == 'text.onnx':
                    download_text_model(binary)
                else:
                    with open_url(DOWNLOADS[name]) as response:
                        shutil.copyfileobj(response, binary, 1 << 20)
            if not valid(partial, manifest[name]):
                raise ValueError(f'Checksum mismatch for {name}')
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    print('Model files are ready.')


if __name__ == '__main__':
    main()
