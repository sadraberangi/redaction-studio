from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path
from threading import Event
from time import monotonic
import os
import shutil
import subprocess
import tempfile

import av
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from detectors import Box

try:
    from pillow_heif import register_heif_opener
except ImportError:
    pass
else:
    register_heif_opener()


VIDEO_SUFFIXES = {'.mp4', '.m4v', '.mov', '.mkv', '.webm', '.avi', '.mpg', '.mpeg', '.mts', '.m2ts',
                  '.wmv', '.flv', '.3gp', '.ts', '.vob', '.mxf', '.ogv', '.mjpeg', '.asf'}
CLOCK = Fraction(1, 90000)
LOCAL_PROTOCOLS = {'protocol_whitelist': 'file,pipe'}
BLACK_FRAME = (0, 0, 0)
CREATE_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Options:
    categories: tuple
    mute: bool = True
    replace_speech: bool = False
    speech_language: str | None = None
    redact_spoken: bool = False


@dataclass
class Source:
    frames: object
    is_video: bool = False
    audio: bool = False
    rate: Fraction = Fraction(25)
    start: Fraction = Fraction(0)
    total: int = 0
    duration: Fraction = Fraction(0)


@dataclass(frozen=True)
class Result:
    path: Path
    frames: int
    counts: dict
    audio: str = ''


def cancelled(stop):
    if stop.is_set():
        raise Cancelled()


def pil_frame(image):
    corrected = ImageOps.exif_transpose(image)
    if 'A' in corrected.getbands() or 'transparency' in corrected.info:
        rgba = corrected.convert('RGBA')
        backdrop = Image.new('RGBA', rgba.size, 'white')
        corrected = Image.alpha_composite(backdrop, rgba)
    return cv2.cvtColor(np.asarray(corrected.convert('RGB')), cv2.COLOR_RGB2BGR)


def pil_frames(image, start=0):
    pts = Fraction(0)
    for index in range(start, getattr(image, 'n_frames', 1)):
        image.seek(index)
        delay = Fraction(max(1, int(image.info.get('duration') or 100)), 1000)
        yield pil_frame(image), pts, delay
        pts += delay


def decoded_frames(container, stream, rate):
    last_pts = None
    last_duration = 1 / rate
    for frame in container.decode(stream):
        pts = frame.pts * frame.time_base if frame.pts is not None and frame.time_base else None
        if pts is None:
            pts = last_pts + last_duration if last_pts is not None else Fraction(0)
        duration = frame.duration * frame.time_base if frame.duration and frame.time_base else 1 / rate
        last_pts, last_duration = pts, duration
        data = frame.to_ndarray(format='bgr24')
        rotation = frame.rotation % 360
        if rotation:
            if rotation not in (90, 180, 270):
                raise ValueError(f'Unsupported video rotation ({frame.rotation}°).')
            data = np.ascontiguousarray(np.rot90(data, rotation // 90))
        yield data, pts, duration


@contextmanager
def open_media(path):
    try:
        image = Image.open(path)
    except UnidentifiedImageError:
        image = None
    if image is not None:
        with image:
            count = getattr(image, 'n_frames', 1)
            start = int(getattr(image, 'default_image', False) and count > 1)
            yield Source(pil_frames(image, start), count > 1, total=count - start)
        return

    with path.open('rb') as raw, av.open(raw, options=LOCAL_PROTOCOLS) as container:
        streams = [stream for stream in container.streams.video if not stream.disposition & av.stream.Disposition.attached_pic]
        if not streams:
            raise ValueError('This file has no decodable picture or video stream.')
        stream = streams[0]
        rate = stream.average_rate or stream.guessed_rate or Fraction(25)
        rate = min(Fraction(240), max(Fraction(1), rate))
        stream.thread_type = 'AUTO'
        frames = decoded_frames(container, stream, rate)
        first = next(frames, None)
        if first is None:
            raise ValueError('No video frames could be decoded.')
        audio = bool(container.streams.audio)
        video = audio or path.suffix.lower() in VIDEO_SUFFIXES
        if not video:
            following = next(frames, None)
            if following is not None:
                frames = chain((following,), frames)
                video = True
        start = Fraction(container.start_time or 0, av.time_base)
        duration = Fraction(container.duration or 0, av.time_base)
        yield Source(chain((first,), frames), video, audio, rate, start, stream.frames, duration)


def preview(path):
    with open_media(path) as source:
        first = next(source.frames, None)
        if first is None:
            raise ValueError('No picture could be decoded.')
        return Image.fromarray(cv2.cvtColor(first[0], cv2.COLOR_BGR2RGB)), source.is_video


def apply_masks(image, boxes, manual):
    height, width = image.shape[:2]
    for box in boxes:
        box.paint(image)
    for left, top, right, bottom in manual:
        Box(int(left * width), int(top * height), int(np.ceil(right * width)), int(np.ceil(bottom * height))).paint(image)
    return image


def redacted_frames(source, detectors, categories, manual, counts, stop, progress):
    # Look ahead and behind by two frames to cover brief detector dropouts.
    pending = deque()
    previous = deque(maxlen=2)
    lookahead = 2 if source.is_video else 0
    last_update = 0

    def emit():
        image, pts, duration, current, protected = pending.popleft()
        neighbors = chain(previous, (current,), (item[3] for item in pending)) if lookahead else (current,)
        masks = []
        for group in neighbors:
            for category, boxes in group.items():
                for box in boxes:
                    pieces = (box,)
                    if category == 'text':
                        for plate in protected:
                            pieces = tuple(part for piece in pieces for part in piece.without(plate))
                    masks.extend(pieces)
        painted = apply_masks(image, masks, manual)
        previous.append(current)
        return painted, pts, duration

    for number, (image, pts, duration) in enumerate(source.frames, 1):
        cancelled(stop)
        found = detectors.detect(image, categories)
        counts.update({key: len(found[key]) for key in found})
        protected = detectors.protected_plates(image, categories)
        pending.append((image, pts, duration, found, protected))
        if len(pending) > lookahead:
            yield emit()
        now = monotonic()
        if now - last_update > 0.18:
            ratio = number / source.total if source.total else float((pts - source.start) / source.duration) if source.duration else None
            progress(number, None if ratio is None else min(0.99, max(0, ratio)))
            last_update = now
    while pending:
        cancelled(stop)
        yield emit()


def encode_video(path, frames, rate, stop):
    first, first_pts, first_duration = next(frames)
    height, width = first.shape[:2]
    with av.open(str(path), mode='w', format='mp4', options={'movflags': '+faststart'}) as output:
        track = output.add_stream('libx264', rate=rate)
        track.width, track.height = width + width % 2, height + height % 2
        track.pix_fmt = 'yuv420p'
        track.codec_context.time_base = CLOCK
        track.codec_context.thread_count = 2
        track.options = {'preset': 'veryfast', 'crf': '20', 'bf': '0'}
        previous_pts = -1
        for number, (image, pts, duration) in enumerate(chain(((first, first_pts, first_duration),), frames), 1):
            cancelled(stop)
            if image.shape[:2] != (height, width):
                raise ValueError('The frame size changes inside this input. Split it into fixed-size clips first.')
            if width % 2 or height % 2:
                image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT, value=BLACK_FRAME)
            frame = av.VideoFrame.from_ndarray(image, format='bgr24')
            frame.pts = max(previous_pts + 1, round((pts - first_pts) / CLOCK))
            frame.time_base = CLOCK
            frame.duration = max(1, round(duration / CLOCK))
            previous_pts = frame.pts
            output.mux(track.encode(frame))
        output.mux(track.encode())
    return first_pts, number


def ffmpeg(arguments, stop, operation):
    executable = shutil.which('ffmpeg')
    if executable is None:
        raise RuntimeError('FFmpeg is required for this audio mode. Install FFmpeg and add it to PATH.')
    command = [executable, '-nostdin', '-hide_banner', '-loglevel', 'error', *arguments]
    with tempfile.TemporaryFile() as logs:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=logs, creationflags=CREATE_NO_WINDOW)
        try:
            while process.poll() is None:
                if stop.wait(0.15):
                    raise Cancelled()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            logs.seek(0)
            message = logs.read(1200).decode('utf-8', errors='replace').strip()
            raise RuntimeError(f'{operation} failed. {message}')


def keep_audio(video, original, destination, delay, stop):
    ffmpeg(['-i', str(video), '-itsoffset', f'{float(delay):.9f}', '-protocol_whitelist', 'file,pipe', '-i', str(original),
            '-map', '0:v:0', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac',
            '-af', 'aresample=async=1:first_pts=0', '-map_metadata', '-1', '-map_metadata:s', '-1',
            '-map_chapters', '-1', '-movflags', '+faststart', str(destination)], stop, 'Preserving original audio')


def publish_output(temporary, directory, suffix):
    # On a concurrent run, exclusively reserve a different numbered name.
    for number in range(1, 1_000_000):
        destination = directory / f'redacted_{number:04d}{suffix}'
        try:
            with destination.open('xb'):
                pass
        except FileExistsError:
            continue
        try:
            os.replace(temporary, destination)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
        return destination
    raise OSError('Choose a different output folder. All numbered filenames are in use.')


def process_file(path, output_dir, options, detectors, *, manual=(), stop=None, progress=lambda *_: None,
                 speech=None, review=None, stage=lambda *_: None):
    stop = stop or Event()
    cancelled(stop)
    counts = Counter({key: 0 for key in options.categories})
    if manual:
        counts['manual'] = len(manual)
    audio_note = ''
    with open_media(path) as source, tempfile.TemporaryDirectory(prefix='.redacting-', dir=output_dir) as scratch:
        if not options.categories and not manual and not (source.audio and (options.mute or options.replace_speech)):
            raise ValueError('Choose a visual redaction, add a manual mask, or redact existing audio.')
        suffix = '.mp4' if source.is_video else '.png'
        temporary = Path(scratch) / f'visual{suffix}'
        frames = redacted_frames(source, detectors, options.categories, manual, counts, stop, progress)
        if source.is_video:
            first_pts, number = encode_video(temporary, frames, source.rate, stop)
            if source.audio and options.replace_speech:
                if speech is None or (options.redact_spoken and review is None):
                    raise ValueError('Speech replacement requires a speech processor and a review handler when review is on.')
                temporary, audio_note = speech.replace_audio(temporary, path, Path(scratch), source.start - first_pts,
                                                              options.speech_language, options.redact_spoken,
                                                              review, stop, stage)
            elif source.audio and not options.mute:
                with_audio = Path(scratch) / 'with-audio.mp4'
                keep_audio(temporary, path, with_audio, source.start - first_pts, stop)
                temporary = with_audio
                audio_note = 'Original audio kept'
            elif source.audio:
                audio_note = 'Audio removed'
        else:
            first = next(frames, None)
            if first is None:
                raise ValueError('No picture could be decoded.')
            Image.fromarray(cv2.cvtColor(first[0], cv2.COLOR_BGR2RGB)).save(temporary, format='PNG')
            number = 1
        cancelled(stop)
        destination = publish_output(temporary, output_dir, suffix)
    progress(number, 1.0)
    return Result(destination, number, dict(counts), audio_note)
