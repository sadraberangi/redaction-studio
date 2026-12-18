from dataclasses import dataclass, replace
from pathlib import Path
import re
import wave

import av
import numpy as np

from media import cancelled, ffmpeg


MODELS = Path(__file__).with_name('models') / 'speech'
LANGUAGES = {'Auto (English / Persian)': None, 'English': 'en', 'Persian': 'fa'}
REDACTED = '[REDACTED]'
EMAIL = re.compile(r'(?<![\w@])[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}(?![\w@])')
NUMBER = re.compile(r'(?<!\d)\+?\d(?:[\s().\-–]*\d){6,}(?!\d)')
DETAIL_CUE = re.compile(
    r'\b(?:my name is|address is|phone number|social security|passport number|date of birth)\b'
    r'|(?:اسم من|نام من|شماره تلفن|شماره تماس|نشانی|آدرس|کد ملی|تاریخ تولد)', re.IGNORECASE,
)


class ReviewSkipped(Exception):
    pass


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    note: str = ''


def suggest_redaction(segment):
    text = EMAIL.sub(REDACTED, segment.text)
    text = NUMBER.sub(REDACTED, text)
    note = 'Numbers or email masked' if text != segment.text else ''
    if DETAIL_CUE.search(segment.text):
        note = 'Check spoken details' if not note else f'{note} · check details'
    return replace(segment, text=text, note=note)


def extract_dialogue(original, destination, delay, duration, stop):
    ffmpeg(['-itsoffset', f'{float(delay):.9f}', '-protocol_whitelist', 'file,pipe', '-i', str(original),
            '-map', '0:a:0', '-vn', '-af', 'aresample=async=1:first_pts=0', '-ac', '1', '-ar', '16000',
            '-t', f'{duration:.9f}', '-c:a', 'pcm_s16le', str(destination)], stop, 'Speech extraction')


def tempo(samples, rate, speed):
    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=rate, format='fltp', layout='mono')
    previous = source
    while speed > 2.0:
        node = graph.add('atempo', '2.0')
        previous.link_to(node)
        previous = node
        speed /= 2.0
    node = graph.add('atempo', f'{speed:.8f}')
    previous.link_to(node)
    sink = graph.add('abuffersink')
    node.link_to(sink)
    graph.configure()
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[None, :]), format='fltp', layout='mono')
    frame.sample_rate = rate
    source.push(frame)
    source.push(None)
    pieces = []
    while True:
        try:
            pieces.append(sink.pull().to_ndarray()[0])
        except av.error.EOFError:
            break
    return np.concatenate(pieces) if pieces else np.empty(0, np.float32)


def fit_speech(samples, rate, allotted):
    if len(samples) <= allotted:
        return samples
    if allotted < rate / 10 or len(samples) > allotted * 4:
        raise ValueError('A transcript segment is too long for its time slot. Shorten it or clear the segment.')
    adjusted = tempo(samples, rate, len(samples) / (allotted * 0.96))
    if not len(adjusted):
        raise ValueError('A transcript segment is too short to fit clearly. Edit or clear that segment.')
    if len(adjusted) > allotted:
        positions = np.linspace(0, len(adjusted) - 1, allotted)
        adjusted = np.interp(positions, np.arange(len(adjusted)), adjusted).astype(np.float32)
    return adjusted


def write_silence(track, count, stop):
    block = bytes(65536)
    while count:
        cancelled(stop)
        amount = min(count, len(block) // 2)
        track.writeframesraw(block[:2 * amount])
        count -= amount


class SpeechProcessor:
    def __init__(self):
        self.recognizer = None
        self.voices = {}

    def transcribe(self, audio, language, stop):
        if self.recognizer is None:
            from faster_whisper import WhisperModel

            model_path = MODELS / 'whisper-base'
            if not all((model_path / name).is_file() for name in ('config.json', 'model.bin', 'tokenizer.json')):
                raise RuntimeError('The speech recognition model is missing from this installation.')
            self.recognizer = WhisperModel(str(model_path), device='cpu', compute_type='int8',
                                            cpu_threads=4, local_files_only=True)
        segments, info = self.recognizer.transcribe(str(audio), language=language, task='transcribe', beam_size=4,
                                                    vad_filter=True, vad_parameters={'min_silence_duration_ms': 550},
                                                    condition_on_previous_text=False)
        recognized = []
        for segment in segments:
            cancelled(stop)
            text = segment.text.strip()
            if text:
                recognized.append(Segment(segment.start, segment.end, text))
        if recognized and info.language not in ('en', 'fa'):
            raise ValueError('Automatic language detection selected a language outside English and Persian. Set the speech language for this clip.')
        return info.language, recognized

    def voice(self, language):
        if language not in self.voices:
            from piper import PiperVoice

            model = MODELS / language / 'model.onnx'
            if not model.is_file() or not model.with_suffix('.onnx.json').is_file():
                raise RuntimeError('The synthetic voice model is missing from this installation.')
            self.voices[language] = PiperVoice.load(model)
        return self.voices[language]

    def render(self, path, segments, language, duration, stop):
        from piper.config import SynthesisConfig

        voice = self.voice(language)
        config = SynthesisConfig(speaker_id=0 if voice.config.num_speakers > 1 else None)
        rate = voice.config.sample_rate
        total = round(duration * rate)
        marker = 'حذف شد' if language == 'fa' else 'redacted'
        with wave.open(str(path), 'wb') as track:
            track.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
            cursor = 0
            for index, segment in enumerate(segments):
                cancelled(stop)
                text = segment.text.strip().replace(REDACTED, marker)
                if not text:
                    continue
                start = max(cursor, min(total, round(segment.start * rate)))
                if start >= total:
                    break
                following = segments[index + 1].start if index + 1 < len(segments) else duration
                end = min(total, round(min(following, max(segment.end + 0.20, segment.start + 0.28)) * rate))
                if end <= start:
                    continue
                chunks = [chunk.audio_float_array for chunk in voice.synthesize(text, syn_config=config)]
                if not chunks:
                    raise ValueError('The synthetic voice could not read a segment. Review its text or clear it.')
                output = fit_speech(np.concatenate(chunks), rate, end - start)
                write_silence(track, start - cursor, stop)
                track.writeframesraw((np.clip(output, -1, 1) * 32767).astype('<i2').tobytes())
                cursor = start + len(output)
            write_silence(track, total - cursor, stop)

    def replace_audio(self, video, original, scratch, delay, language, redact, review, stop, stage):
        extracted = scratch / 'dialogue.wav'
        with av.open(str(video)) as redacted:
            stream = redacted.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else redacted.duration / av.time_base
        stage('Transcribing speech locally…')
        try:
            extract_dialogue(original, extracted, delay, duration, stop)
            language, segments = self.transcribe(extracted, language, stop)
        finally:
            extracted.unlink(missing_ok=True)
        cancelled(stop)
        if not segments:
            return video, 'No speech detected. Export is silent.'
        if redact:
            stage('Waiting for transcript review…')
            segments = review(language, [suggest_redaction(segment) for segment in segments])
            if segments is None:
                raise ReviewSkipped()
        if not any(segment.text.strip() for segment in segments):
            return video, 'All transcript segments cleared. Export is silent.'
        stage('Generating synthetic speech…')
        spoken = scratch / 'synthetic.wav'
        self.render(spoken, segments, language, duration, stop)
        destination = scratch / 'synthetic.mp4'
        ffmpeg(['-i', str(video), '-i', str(spoken), '-map', '0:v:0', '-map', '1:a:0',
                '-c:v', 'copy', '-c:a', 'aac', '-map_metadata', '-1', '-map_metadata:s', '-1',
                '-map_chapters', '-1', '-movflags', '+faststart', str(destination)], stop, 'Synthetic audio export')
        return destination, 'Synthetic speech'
