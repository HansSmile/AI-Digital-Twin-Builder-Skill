"""
基于 3D-Speaker CAM++ (campplus.onnx) 的轻量级高精声纹特征提取与说话人分离模块。

特点：
- 纯 NumPy 实现 Kaldi 兼容 80 维 FBank 特征（16kHz, 25ms Povey 窗, 10ms 帧移, 均值归一化）+ ONNXRuntime 推理；
- 无需加载数 GB 的 PyTorch / Torchaudio 环境即可毫秒级完成说话人声纹比对；
- 支持通过 FFmpeg 管道直接按路径解码外部大目录音频，零文件拷贝。
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime

from .config import SHARED_MODELS_ROOT


def get_ffmpeg_exe() -> str:
    archived_ff = SHARED_MODELS_ROOT / "py_libs" / "ffmpeg-bin" / "ffmpeg.exe"
    if archived_ff.exists():
        return str(archived_ff)
    return "ffmpeg"


def load_audio_16k_mono(audio_path: Path, start_sec: float = 0.0, duration_sec: Optional[float] = None) -> np.ndarray:
    """
    读取任意音频文件（WAV/MP3/M4A/MP4）并转为 16kHz 单声道 float32 波形 [-1.0, 1.0]。
    对单声道 16bit PCM WAV 走原生极速切片，对 MP3/MP4 走 FFmpeg 内存管道（不产生任何磁盘副本）。
    """
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2:
                    rate = wf.getframerate()
                    start_frame = max(0, int(round(start_sec * rate)))
                    wf.setpos(min(start_frame, wf.getnframes()))
                    n_frames = (
                        wf.getnframes() - start_frame
                        if duration_sec is None
                        else max(0, int(round(duration_sec * rate)))
                    )
                    pcm = np.frombuffer(wf.readframes(n_frames), dtype="<i2").astype(np.float32) / 32768.0
                    if rate != 16000 and len(pcm) > 0:
                        target_len = int(round(len(pcm) * 16000 / rate))
                        pcm = np.interp(
                            np.linspace(0, len(pcm) - 1, target_len),
                            np.arange(len(pcm)),
                            pcm,
                        ).astype(np.float32)
                    return pcm
        except wave.Error:
            pass

    cmd = [get_ffmpeg_exe(), "-nostdin", "-v", "error"]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if duration_sec is not None and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(["-i", str(audio_path), "-ar", "16000", "-ac", "1", "-f", "s16le", "-"])
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def _hz_to_mel(freq: float | np.ndarray) -> float | np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(freq) / 700.0)


def _mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * (np.exp(np.asarray(mel) / 1127.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    num_mel_bins: int = 80,
    low_freq: float = 20.0,
    high_freq: Optional[float] = None,
) -> np.ndarray:
    high = high_freq if high_freq is not None else sample_rate / 2.0
    mel_points = np.linspace(_hz_to_mel(low_freq), _hz_to_mel(high), num_mel_bins + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)

    fbank = np.zeros((num_mel_bins, n_fft // 2 + 1), dtype=np.float32)
    for m in range(num_mel_bins):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up_slope = (fft_freqs - left) / max(center - left, 1e-8)
        down_slope = (right - fft_freqs) / max(right - center, 1e-8)
        fbank[m] = np.maximum(0.0, np.minimum(up_slope, down_slope))
    return fbank


_MEL_FBANK_80 = _build_mel_filterbank(16000, 512, 80)
_POVEY_WIN_400 = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 399.0), 0.85).astype(np.float32)


def compute_kaldi_fbank_80(waveform_16k: np.ndarray) -> np.ndarray:
    """计算与 torchaudio.compliance.kaldi.fbank 对齐的 80 维均值归一化特征 (T, 80)。"""
    # Kaldi 默认按 int16 幅度尺度缩放波形
    sig = waveform_16k.astype(np.float32) * 32768.0
    frame_len = 400   # 25ms @ 16kHz
    frame_shift = 160 # 10ms @ 16kHz
    if len(sig) < frame_len:
        sig = np.pad(sig, (0, frame_len - len(sig)))

    num_frames = 1 + (len(sig) - frame_len) // frame_shift
    strides = (sig.strides[0] * frame_shift, sig.strides[0])
    frames = np.lib.stride_tricks.as_strided(sig, shape=(num_frames, frame_len), strides=strides).copy()

    # 去直流分量 + 0.97 预加重 + Povey 窗
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    frames[:, 0] *= 1.0 - 0.97
    frames *= _POVEY_WIN_400

    spec_power = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2
    mel_energy = np.maximum(spec_power @ _MEL_FBANK_80.T, np.finfo(np.float32).eps)
    log_mel = np.log(mel_energy).astype(np.float32)
    # 逐句 CMN 均值归一化（与 CosyVoiceFrontEnd._extract_spk_embedding 一致）
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (na * nb))


class CAMPlusSpeakerIdentifier:
    """基于 campplus.onnx 的说话人声纹提取与身份判别器。"""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        onnx_file = model_path or (SHARED_MODELS_ROOT / "CosyVoice3" / "campplus.onnx")
        if not onnx_file.exists():
            raise FileNotFoundError(f"未找到声纹模型: {onnx_file}")
        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(
            str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.enrolled_centroids: Dict[str, np.ndarray] = {}

    def extract_embedding(self, waveform_16k: np.ndarray) -> Optional[np.ndarray]:
        """提取 L2 归一化后的 192 维说话人声纹向量；语音过短（<0.35秒）返回 None。"""
        if len(waveform_16k) < int(0.35 * 16000):
            return None
        # 对超长片段截取前 20 秒计算声纹以兼顾精度与速度
        clip = waveform_16k[: 20 * 16000]
        feat = compute_kaldi_fbank_80(clip)[np.newaxis, :, :]
        emb = self.session.run(None, {self.input_name: feat})[0].flatten().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 1e-8 else emb

    def enroll_speaker(self, speaker_id: str, clips_16k: Sequence[np.ndarray]) -> np.ndarray:
        """用多段已确认参考干声注册某位说话人的中心声纹向量。"""
        embs = [e for c in clips_16k if (e := self.extract_embedding(c)) is not None]
        if not embs:
            raise ValueError(f"无法为说话人 {speaker_id} 提取有效声纹样本")
        centroid = np.mean(np.stack(embs, axis=0), axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
        self.enrolled_centroids[speaker_id] = centroid
        return centroid

    def identify_waveform(
        self,
        waveform_16k: np.ndarray,
        mother_threshold: float = 0.36,
        margin: float = 0.06,
    ) -> Tuple[str, Dict[str, float]]:
        """
        对单段音频计算与已注册说话人（如 mother / son_interviewer）的余弦相似度并给出判别标签。
        """
        emb = self.extract_embedding(waveform_16k)
        if emb is None:
            return "too_short", {}

        scores = {spk: round(cosine_similarity(emb, cen), 4) for spk, cen in self.enrolled_centroids.items()}
        m_sim = scores.get("mother", -1.0)
        other_best_spk = None
        other_best_sim = -1.0
        for spk, sc in scores.items():
            if spk != "mother" and sc > other_best_sim:
                other_best_sim = sc
                other_best_spk = spk

        if m_sim >= mother_threshold and (m_sim - other_best_sim) >= margin:
            return "mother", scores
        if other_best_spk and other_best_sim >= mother_threshold and (other_best_sim - m_sim) >= margin:
            return other_best_spk, scores
        if m_sim >= mother_threshold + 0.08:
            return "mother", scores
        return "other_or_uncertain", scores
