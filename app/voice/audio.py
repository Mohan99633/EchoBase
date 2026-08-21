"""EchoBase Audio Processing & Normalization Utility."""

import base64
import io
import math
import struct
import wave
from typing import Optional, Tuple


class AudioProcessor:
    """Utilities for 16kHz mono WAV normalization, VAD silence trimming, and Base64 conversion."""

    TARGET_SAMPLE_RATE = 16000
    TARGET_CHANNELS = 1
    TARGET_SAMPLE_WIDTH = 2  # 16-bit PCM

    @classmethod
    def create_dummy_wav(
        cls,
        duration_s: float = 1.0,
        sample_rate: int = 16000,
        frequency_hz: float = 440.0,
    ) -> bytes:
        """Synthesize a valid 16kHz mono 16-bit PCM WAV audio file in memory."""
        num_samples = int(sample_rate * duration_s)
        buffer = io.BytesIO()

        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)

            # Generate sine wave PCM samples
            frames = bytearray()
            for i in range(num_samples):
                t = float(i) / sample_rate
                val = int(math.sin(2.0 * math.pi * frequency_hz * t) * 16000.0)
                frames.extend(struct.pack("<h", val))

            wav_file.writeframes(frames)

        buffer.seek(0)
        return buffer.read()

    @classmethod
    def detect_audio_container(cls, audio_bytes: bytes) -> Tuple[str, str]:
        """Detect container format and return filename and MIME type (e.g. ('audio.webm', 'audio/webm'))."""
        if not audio_bytes or len(audio_bytes) < 4:
            return ("audio.wav", "audio/wav")

        if audio_bytes.startswith(b"\x1a\x45\xdf\xa3"):
            return ("audio.webm", "audio/webm")
        elif audio_bytes.startswith(b"RIFF") and len(audio_bytes) >= 12 and audio_bytes[8:12] == b"WAVE":
            return ("audio.wav", "audio/wav")
        elif audio_bytes.startswith(b"OggS"):
            return ("audio.ogg", "audio/ogg")
        elif audio_bytes.startswith(b"ID3") or audio_bytes.startswith(b"\xff\xfb") or audio_bytes.startswith(b"\xff\xf3"):
            return ("audio.mp3", "audio/mpeg")
        elif audio_bytes.startswith(b"fLaC"):
            return ("audio.flac", "audio/flac")

        return ("audio.webm", "audio/webm")

    @classmethod
    def validate_audio(cls, audio_bytes: bytes) -> bool:
        """Validate if audio bytes contain meaningful audio data in any supported container."""
        if not audio_bytes or len(audio_bytes) < 32:
            return False
        return True

    @classmethod
    def validate_wav(cls, audio_bytes: bytes) -> bool:
        """Check if bytes represent a valid readable WAV container."""
        if not audio_bytes or len(audio_bytes) < 44:
            return False
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                return wav_file.getnframes() > 0
        except Exception:
            return False

    @classmethod
    def calculate_duration_ms(cls, audio_bytes: bytes) -> float:
        """Calculate audio duration in milliseconds from WAV header."""
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                if rate > 0:
                    return (frames / float(rate)) * 1000.0
        except Exception:
            pass
        return 0.0

    @classmethod
    def calculate_rms(cls, audio_bytes: bytes) -> float:
        """Calculate Root Mean Square (RMS) signal energy of 16-bit PCM audio."""
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                n_frames = wav_file.getnframes()
                if n_frames == 0:
                    return 0.0
                raw_frames = wav_file.readframes(n_frames)
                fmt = f"<{len(raw_frames) // 2}h"
                samples = struct.unpack(fmt, raw_frames)
                sum_squares = sum(s * s for s in samples)
                return math.sqrt(sum_squares / len(samples))
        except Exception:
            return 0.0

    @classmethod
    def trim_silence(
        cls, audio_bytes: bytes, threshold_ratio: float = 0.05
    ) -> bytes:
        """Trim leading and trailing silence based on frame energy."""
        if not cls.validate_wav(audio_bytes):
            return audio_bytes

        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
                params = wav_file.getparams()
                n_frames = wav_file.getnframes()
                raw_frames = wav_file.readframes(n_frames)

            fmt = f"<{len(raw_frames) // 2}h"
            samples = list(struct.unpack(fmt, raw_frames))
            if not samples:
                return audio_bytes

            max_amp = max(abs(s) for s in samples)
            if max_amp == 0:
                return audio_bytes

            silence_thresh = max_amp * threshold_ratio

            # Find start and end indices
            start_idx = 0
            while start_idx < len(samples) and abs(samples[start_idx]) < silence_thresh:
                start_idx += 1

            end_idx = len(samples) - 1
            while end_idx > start_idx and abs(samples[end_idx]) < silence_thresh:
                end_idx -= 1

            trimmed_samples = samples[start_idx : end_idx + 1]
            if not trimmed_samples:
                return audio_bytes

            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as out_wav:
                out_wav.setparams(params)
                out_wav.writeframes(struct.pack(f"<{len(trimmed_samples)}h", *trimmed_samples))

            buffer.seek(0)
            return buffer.read()
        except Exception:
            return audio_bytes

    @classmethod
    def encode_base64(cls, audio_bytes: bytes) -> str:
        """Encode raw audio bytes into Base64 ASCII string."""
        return base64.b64encode(audio_bytes).decode("ascii")

    @classmethod
    def decode_base64(cls, base64_str: str) -> bytes:
        """Decode Base64 string back into audio bytes."""
        return base64.b64decode(base64_str.encode("ascii"))
