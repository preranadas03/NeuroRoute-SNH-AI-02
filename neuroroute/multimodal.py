"""Real multimodal Vision (OpenCV/Pillow) and Audio (WAV/NumPy FFT) preprocessors."""

import base64
import io
import wave
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image


def _strip_data_url_prefix(b64_data: str) -> str:
    if "," in b64_data and b64_data.strip().startswith("data:"):
        return b64_data.split(",", 1)[1]
    return b64_data


class VisionPreprocessor:
    """Extracts structural, spectral, and perceptual descriptors from images."""

    def analyze(self, image_b64: Optional[str], image_name: Optional[str] = None) -> Dict[str, Any]:
        if not image_b64:
            return {
                "has_payload": False,
                "mode": "prompt_only",
                "summary": "No raw image bytes attached; routing flagged visual intent from prompt context.",
            }

        try:
            raw = base64.b64decode(_strip_data_url_prefix(image_b64))
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
            width, height = pil_img.size
            arr = np.array(pil_img)

            # Brightness & contrast
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            mean_brightness = float(np.mean(gray))
            contrast_std = float(np.std(gray))

            # Edge density via Canny
            edges = cv2.Canny(gray, 80, 180)
            edge_density = float(np.count_nonzero(edges)) / float(edges.size)

            # Contour complexity (proxy for object/text/diagram richness)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            significant_contours = sum(1 for c in contours if cv2.contourArea(c) > 25)

            # Dominant RGB channel summary
            mean_rgb = [round(float(x), 1) for x in np.mean(arr, axis=(0, 1))]
            scene_hint = self._classify_visual_complexity(edge_density, significant_contours, contrast_std)

            return {
                "has_payload": True,
                "filename": image_name or "uploaded_image",
                "resolution": f"{width}x{height}",
                "aspect_ratio": round(width / max(1, height), 2),
                "mean_brightness": round(mean_brightness, 1),
                "contrast_std": round(contrast_std, 1),
                "edge_density": round(edge_density, 4),
                "significant_contours": significant_contours,
                "mean_rgb": mean_rgb,
                "scene_hint": scene_hint,
                "summary": (
                    f"Image {width}x{height} ({scene_hint}), edge_density={edge_density:.3f}, "
                    f"contours={significant_contours}, contrast={contrast_std:.1f}."
                ),
            }
        except Exception as exc:
            return {
                "has_payload": True,
                "error": str(exc),
                "summary": f"Vision preprocessor encountered malformed image data: {exc}",
            }

    @staticmethod
    def _classify_visual_complexity(edge_density: float, contours: int, contrast: float) -> str:
        if edge_density > 0.12 or contours > 45:
            return "dense_diagram_or_text_scene"
        if contrast > 55 and contours >= 8:
            return "structured_multi_object_scene"
        return "low_clutter_or_uniform_scene"


class AudioPreprocessor:
    """Extracts temporal and FFT spectral features from WAV audio payloads."""

    def analyze(self, audio_b64: Optional[str], audio_name: Optional[str] = None) -> Dict[str, Any]:
        if not audio_b64:
            return {
                "has_payload": False,
                "mode": "prompt_only",
                "summary": "No raw audio bytes attached; routing flagged acoustic intent from prompt context.",
            }

        try:
            raw = base64.b64decode(_strip_data_url_prefix(audio_b64))
            with wave.open(io.BytesIO(raw), "rb") as wf:
                channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()
                frames = wf.readframes(n_frames)

            dtype = np.int16 if sample_width == 2 else np.uint8
            samples = np.frombuffer(frames, dtype=dtype).astype(np.float32)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            if sample_width == 2:
                samples /= 32768.0
            else:
                samples = (samples - 128.0) / 128.0

            duration_sec = len(samples) / max(1, sample_rate)
            rms_energy = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
            zcr = float(np.mean(np.abs(np.diff(np.signbit(samples))))) if len(samples) > 1 else 0.0

            # Dominant frequency via FFT
            dominant_freq_hz = 0.0
            speech_band_ratio = 0.0
            if len(samples) > 8:
                spectrum = np.abs(np.fft.rfft(samples))
                freqs = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
                peak_idx = int(np.argmax(spectrum))
                dominant_freq_hz = float(freqs[peak_idx])
                speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
                total_energy = float(np.sum(spectrum)) + 1e-9
                speech_band_ratio = float(np.sum(spectrum[speech_mask])) / total_energy

            acoustic_class = (
                "speech_dominant_signal"
                if speech_band_ratio > 0.45
                else ("tonal_or_alarm_signal" if rms_energy > 0.05 else "low_energy_ambient")
            )

            return {
                "has_payload": True,
                "filename": audio_name or "uploaded_audio.wav",
                "sample_rate_hz": sample_rate,
                "channels": channels,
                "duration_sec": round(duration_sec, 3),
                "rms_energy": round(rms_energy, 4),
                "zero_crossing_rate": round(zcr, 4),
                "dominant_freq_hz": round(dominant_freq_hz, 1),
                "speech_band_ratio": round(speech_band_ratio, 3),
                "acoustic_class": acoustic_class,
                "summary": (
                    f"Audio {duration_sec:.2f}s @ {sample_rate}Hz ({acoustic_class}), "
                    f"peak_freq={dominant_freq_hz:.1f}Hz, RMS={rms_energy:.3f}."
                ),
            }
        except Exception as exc:
            return {
                "has_payload": True,
                "error": str(exc),
                "summary": f"Audio preprocessor requires PCM WAV format or encountered error: {exc}",
            }


def generate_sample_image_b64() -> str:
    """Create a synthetic diagnostic chart PNG (base64) for demo/testing."""
    img = np.full((240, 360, 3), 24, dtype=np.uint8)
    # Grid lines and chart bars
    for x in range(40, 340, 60):
        cv2.line(img, (x, 30), (x, 210), (55, 65, 81), 1)
    bars = [70, 130, 165, 95, 185]
    colors = [(56, 189, 248), (129, 140, 248), (52, 211, 153), (251, 191, 36), (244, 114, 182)]
    for i, (h, col) in enumerate(zip(bars, colors)):
        x0 = 45 + i * 60
        cv2.rectangle(img, (x0, 210 - h), (x0 + 36, 210), col, -1)
    cv2.putText(img, "Latency Profile", (45, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def generate_sample_audio_b64(freq_hz: float = 440.0, duration_sec: float = 0.8) -> str:
    """Create a synthetic speech-band WAV tone (base64) for demo/testing."""
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = 0.35 * np.sin(2 * np.pi * freq_hz * t) + 0.15 * np.sin(2 * np.pi * 880.0 * t)
    pcm = (signal * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

