"""
多情绪分句流式声纹合成服务与本地麦克风语音识别管理器 (VoiceSynthesisService)。

核心特性：
1. 服务启动即异步预热常驻 GPU 守护进程 (`voice_worker_daemon.py`)，消除首次对话的模型冷启动等待；
2. 智能呼吸句切分 (`split_text_for_streaming_tts`)：将回复切分为 16~48 字的自然口语短句，
   既避免超短句导致 CosyVoice3 音色偏年轻，又保证首句音频在约 1.2~1.8 秒内极速产出播放；
3. 支持任意情绪标签 (`calm` / `warm` / `sigh` / `laugh` / `nagging` / `firm`) 自动匹配人物本体 24kHz 纯净情绪声纹槽位；
4. 内置本地 Faster-Whisper 麦克风语音转文字，实现“开口跟妈说话 -> 妈开口回话”的完整闭环。
"""

from __future__ import annotations

import atexit
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .config import SHARED_MODELS_ROOT, WORKSPACE_ROOT
from .speaker_diarizer import get_ffmpeg_exe


def split_text_for_streaming_tts(raw_text: str, min_chars: int = 10, max_chars: int = 38) -> List[str]:
    """
    将回复文本切分为适合 CosyVoice3 零样本流式合成的自然呼吸句组：
    - 首句控制在 10~28 字即刻切出，最大化降低首声延迟（TTFA ~ 1.2s）；
    - 后续句子控制在 12~38 字，保证音色稳定且流水线无缝衔接。
    """
    cleaned = re.sub(r"\[[^\]]*\]|（[^）]*）", "", raw_text).strip()
    if not cleaned:
        return []

    # 按主句末标点与分号切分
    raw_sentences = [
        s.strip()
        for s in re.split(r"(?<=[。！？；!\?\n])", cleaned)
        if s and s.strip()
    ]

    pieces: List[str] = []
    for idx, sent in enumerate(raw_sentences):
        limit = 28 if (idx == 0 and not pieces) else max_chars
        if len(sent) <= limit:
            pieces.append(sent)
        else:
            sub_parts = [p.strip() for p in re.split(r"(?<=[，,、])", sent) if p.strip()]
            buf = ""
            for sp in sub_parts:
                cur_limit = 28 if not pieces else max_chars
                if buf and len(buf) + len(sp) > cur_limit:
                    pieces.append(buf)
                    buf = sp
                else:
                    buf += sp
            if buf:
                pieces.append(buf)

    merged: List[str] = []
    carry = ""
    for p in pieces:
        candidate = (carry + p) if carry else p
        req_min = 10 if not merged else min_chars
        if len(candidate) < req_min:
            carry = candidate
        else:
            merged.append(candidate)
            carry = ""
    if carry:
        if merged and len(merged[-1]) + len(carry) <= max_chars + 10:
            merged[-1] += carry
        else:
            merged.append(carry)

    return merged


MINIMAX_EMOTION_PRESETS: Dict[str, Dict[str, Any]] = {
    "calm": {"speed": 0.96, "vol": 1.0, "pitch": 0},
    "warm": {"speed": 0.95, "vol": 1.0, "pitch": 0},
    "sigh": {"speed": 0.92, "vol": 0.98, "pitch": 0},
    "laugh": {"speed": 0.98, "vol": 1.02, "pitch": 0},
    "nagging": {"speed": 0.97, "vol": 1.02, "pitch": 0},
    "firm": {"speed": 0.96, "vol": 1.02, "pitch": 0},
}


class VoiceSynthesisService:
    """可插拔多情绪流式声纹合成服务（支持 MiniMax Speech 2.8 HD 云端 V2 与本地 GPU 守护进程）+ 本地麦克风 ASR。"""

    def __init__(self, agent_dir: Path, gpu_python: Optional[Path] = None, video_service: Any = None) -> None:
        self.agent_dir = Path(agent_dir).resolve()
        self.video_service = video_service
        self.gpu_python = gpu_python or (WORKSPACE_ROOT / ".runtime" / "gpu-env" / "Scripts" / "python.exe")
        self.worker_script = WORKSPACE_ROOT / "AI数字分身制作skill" / "engine" / "voice_worker_daemon.py"
        self.tts_out_dir = self.agent_dir / "outputs" / "tts_audio"
        self.tts_out_dir.mkdir(parents=True, exist_ok=True)
        self.minimax_cfg_path = WORKSPACE_ROOT / ".runtime" / "minimax_config.json"

        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._worker_state: str = "stopped"  # stopped / warming_up / ready / error
        self._worker_info: Dict[str, Any] = {}
        self._jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._asr_model = None
        self._asr_lock = threading.Lock()
        self._minimax_cfg: Dict[str, Any] = self._load_minimax_config()
        self._dashscope_tts_cfg: Dict[str, Any] = self._load_dashscope_tts_config()
        self.active_provider: str = self._resolve_default_provider()
        if self.active_provider == "dashscope_cosyvoice":
            self._worker_state = "ready"
            self._worker_info = {
                "provider": "dashscope_cosyvoice",
                "model": self._dashscope_tts_cfg.get("model", "cosyvoice-v3.5-plus"),
                "voice_id": self._dashscope_tts_cfg.get("voice_id", ""),
            }
        elif self.active_provider == "minimax":
            self._worker_state = "ready"
            self._worker_info = {
                "provider": "minimax",
                "model": self._minimax_cfg.get("model", "speech-2.8-hd"),
                "voice_id": self._minimax_cfg.get("voice_id", ""),
            }
        atexit.register(self.shutdown)

    def _load_voice_config_file(self) -> Dict[str, Any]:
        vc_path = WORKSPACE_ROOT / ".runtime" / "voice_config.json"
        if not vc_path.is_file():
            return {}
        try:
            return json.loads(vc_path.read_text(encoding="utf-8-sig"))
        except Exception:
            return {}

    def _load_dashscope_tts_config(self) -> Dict[str, Any]:
        vc = self._load_voice_config_file()
        if vc.get("provider") in ("dashscope", "dashscope_cosyvoice"):
            key = str(vc.get("api_key") or "").strip()
            if key and not key.startswith("YOUR_"):
                return {
                    "api_key": key,
                    "model": os.environ.get("TWIN_TTS_MODEL", "").strip() or str(vc.get("model") or "cosyvoice-v3.5-plus"),
                    "base_url": str(vc.get("base_url") or "https://dashscope.aliyuncs.com").rstrip("/"),
                    "voice_id": os.environ.get("TWIN_TTS_VOICE_ID", "").strip() or str(vc.get("voice_id") or ""),
                }
        ds_path = WORKSPACE_ROOT / ".runtime" / "dashscope_config.json"
        if not ds_path.is_file():
            return {}
        try:
            data = json.loads(ds_path.read_text(encoding="utf-8-sig"))
            key = str(data.get("standard_api_key") or data.get("api_key") or "").strip()
            if key and not key.startswith("YOUR_"):
                return {
                    "api_key": key,
                    "model": os.environ.get("TWIN_TTS_MODEL", "").strip() or str(data.get("tts_model") or "cosyvoice-v3.5-plus"),
                    "base_url": str(data.get("base_url") or "https://dashscope.aliyuncs.com").rstrip("/"),
                    "voice_id": os.environ.get("TWIN_TTS_VOICE_ID", "").strip() or str(data.get("tts_voice_id") or ""),
                }
        except Exception:
            pass
        return {}

    def _load_minimax_config(self) -> Dict[str, Any]:
        vc = self._load_voice_config_file()
        if vc.get("provider") == "minimax":
            key = str(vc.get("api_key", "")).strip()
            if key and not key.startswith("YOUR_"):
                return vc
        if not self.minimax_cfg_path.is_file():
            return {}
        try:
            data = json.loads(self.minimax_cfg_path.read_text(encoding="utf-8-sig"))
            key = str(data.get("api_key", "")).strip()
            if key and not key.startswith("YOUR_"):
                return data
        except Exception:
            pass
        return {}

    def _resolve_default_provider(self) -> str:
        env_prov = os.environ.get("TWIN_VOICE_PROVIDER", "").strip()
        if env_prov == "dashscope_cosyvoice" and self._dashscope_tts_cfg.get("api_key"):
            return "dashscope_cosyvoice"
        if env_prov == "minimax" and self._minimax_cfg.get("api_key"):
            return "minimax"
        if env_prov == "local_cosyvoice":
            return "local_cosyvoice"
        vc = self._load_voice_config_file()
        vc_prov = str(vc.get("provider") or "").strip()
        if vc_prov in ("dashscope", "dashscope_cosyvoice") and self._dashscope_tts_cfg.get("api_key"):
            return "dashscope_cosyvoice"
        if vc_prov == "minimax" and self._minimax_cfg.get("api_key"):
            return "minimax"
        if vc_prov in ("local", "local_cosyvoice"):
            return "local_cosyvoice"
        if self._minimax_cfg and self._minimax_cfg.get("provider", "minimax") == "minimax":
            return "minimax"
        if self._dashscope_tts_cfg.get("api_key"):
            return "dashscope_cosyvoice"
        return "local_cosyvoice"

    def is_dashscope_tts_ready(self) -> bool:
        return bool(self._dashscope_tts_cfg.get("api_key"))

    def is_minimax_ready(self) -> bool:
        return bool(self._minimax_cfg.get("api_key"))

    def set_active_voice_id(self, voice_id: str) -> None:
        """按时间轴年代快照动态切换当前活跃的声纹 voice_id。"""
        vid = (voice_id or "").strip()
        if not vid:
            return
        with self._lock:
            self._minimax_cfg["voice_id"] = vid
            self._dashscope_tts_cfg["voice_id"] = vid
            self._worker_info["voice_id"] = vid

    def is_environment_available(self) -> bool:
        if self.active_provider == "dashscope_cosyvoice" and self.is_dashscope_tts_ready():
            return True
        if self.active_provider == "minimax" and self.is_minimax_ready():
            return True
        cosy_dir = SHARED_MODELS_ROOT / "CosyVoice3"
        bank_file = self.agent_dir / "media" / "voice_refs" / "voice_emotion_bank.json"
        return (
            self.gpu_python.is_file()
            and self.worker_script.is_file()
            and (cosy_dir / "llm.pt").is_file()
            and bank_file.is_file()
        )

    def start_warmup_async(self) -> None:
        """后台异步启动并预热声纹引擎（云端模式零冷启动、不占显存）。"""
        with self._lock:
            if self.active_provider == "dashscope_cosyvoice" and self.is_dashscope_tts_ready():
                self._worker_state = "ready"
                return
            if self.active_provider == "minimax" and self.is_minimax_ready():
                self._worker_state = "ready"
                return
            if self._proc is not None and self._proc.poll() is None:
                return
            if not self.is_environment_available():
                self._worker_state = "unavailable"
                return
            self._worker_state = "warming_up"
            env = dict(os.environ)
            env.update(
                PYTHONUTF8="1",
                PYTHONIOENCODING="utf-8",
                TWIN_AGENT_DIR=str(self.agent_dir),
            )
            err_log_dir = WORKSPACE_ROOT / ".runtime"
            err_log_dir.mkdir(parents=True, exist_ok=True)
            self._err_file = open(err_log_dir / "voice_worker.err.log", "w", encoding="utf-8")
            self._proc = subprocess.Popen(
                [str(self.gpu_python), "-B", "-u", str(self.worker_script)],
                cwd=str(WORKSPACE_ROOT),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._err_file,
                text=True,
                encoding="utf-8",
                bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            threading.Thread(target=self._stdout_listener, args=(self._proc,), daemon=True).start()

    def _stdout_listener(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = evt.get("event")
            with self._lock:
                if etype == "worker_ready":
                    self._worker_state = "ready"
                    self._worker_info = evt
                elif etype == "startup_error":
                    self._worker_state = "error"
                    self._worker_info = evt
                elif etype == "chunk_ready":
                    jid = evt.get("job_id")
                    if jid in self._jobs:
                        wav_name = Path(evt["wav_path"]).name
                        self._jobs[jid]["ready_chunks"].append(
                            {
                                "chunk_index": evt["chunk_index"],
                                "clause_text": evt["clause_text"],
                                "wav_filename": wav_name,
                                "url": f"/api/tts_wav?file={wav_name}",
                                "duration_sec": evt["duration_sec"],
                                "chunk_gen_sec": evt["chunk_gen_sec"],
                            }
                        )
                        self._jobs[jid]["first_audio_latency_sec"] = evt.get("first_audio_latency_sec")
                elif etype == "job_completed":
                    jid = evt.get("job_id")
                    if jid in self._jobs:
                        full_name = Path(evt["full_wav_path"]).name
                        self._jobs[jid].update(
                            status="completed",
                            full_wav_filename=full_name,
                            full_wav_url=f"/api/tts_wav?file={full_name}",
                            total_duration_sec=evt["total_duration_sec"],
                            total_gen_sec=evt["total_gen_sec"],
                            first_audio_latency_sec=evt.get("first_audio_latency_sec"),
                        )
                elif etype == "error":
                    jid = evt.get("job_id")
                    if jid and jid in self._jobs:
                        self._jobs[jid].update(status="error", error=evt.get("error", "TTS error"))

        with self._lock:
            if self._proc is proc:
                self._worker_state = "stopped"

    def status(self) -> Dict[str, Any]:
        with self._lock:
            if self.active_provider == "dashscope_cosyvoice" and self.is_dashscope_tts_ready():
                return {
                    "available": True,
                    "provider": "dashscope_cosyvoice",
                    "worker_state": "ready",
                    "worker_alive": True,
                    **self._worker_info,
                }
            if self.active_provider == "minimax" and self.is_minimax_ready():
                return {
                    "available": True,
                    "provider": "minimax",
                    "worker_state": "ready",
                    "worker_alive": True,
                    **self._worker_info,
                }
            alive = self._proc is not None and self._proc.poll() is None
            if not alive and self._worker_state == "ready":
                self._worker_state = "stopped"
            return {
                "available": self.is_environment_available(),
                "provider": self.active_provider,
                "worker_state": self._worker_state,
                "worker_alive": alive,
                **self._worker_info,
            }

    def _run_dashscope_cosyvoice_job(self, job_id: str, clauses: List[str], emotion_tag: str, speed: Optional[float]) -> None:
        from .dashscope_cosyvoice import DashScopeCosyVoiceClient

        t_job = time.time()
        cfg = self._dashscope_tts_cfg
        client = DashScopeCosyVoiceClient(
            api_key=str(cfg["api_key"]).strip(),
            model=str(cfg.get("model", "cosyvoice-v3.5-plus")),
            base_url=str(cfg.get("base_url", "https://dashscope.aliyuncs.com")),
        )
        voice_id = str(cfg.get("voice_id", "")).strip()
        preset = dict(MINIMAX_EMOTION_PRESETS.get(emotion_tag, MINIMAX_EMOTION_PRESETS["calm"]))
        rate = float(speed) if speed is not None else float(preset.get("speed", 0.96))
        vol = int(round(55 * float(preset.get("vol", 1.0))))

        pcm_parts: List[bytes] = []
        sample_rate = 24000
        first_latency: Optional[float] = None
        total_dur = 0.0

        try:
            for idx, clause in enumerate(clauses):
                t_c = time.time()
                wav_name = f"{job_id}_chunk_{idx:02d}.wav"
                wav_path = self.tts_out_dir / wav_name
                client.synthesize_wav(clause, voice_id, wav_path, rate=rate, volume=vol, sample_rate=24000)

                with wave.open(str(wav_path), "rb") as wf:
                    sample_rate = wf.getframerate()
                    frames = wf.readframes(wf.getnframes())
                    dur = wf.getnframes() / float(sample_rate)
                    pcm_parts.append(frames)
                total_dur += dur
                gen_sec = round(time.time() - t_c, 2)
                if first_latency is None:
                    first_latency = round(time.time() - t_job, 2)
                chunk_meta = {
                    "chunk_idx": idx,
                    "text": clause,
                    "wav_filename": wav_name,
                    "wav_url": f"/api/tts_wav?file={wav_name}",
                    "duration_sec": round(dur, 2),
                    "gen_sec": gen_sec,
                    "video_url": None,
                }
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["ready_chunks"].append(chunk_meta)
                        if self._jobs[job_id]["first_audio_latency_sec"] is None:
                            self._jobs[job_id]["first_audio_latency_sec"] = first_latency

            full_name = f"{job_id}_full.wav"
            full_path = self.tts_out_dir / full_name
            with wave.open(str(full_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(b"".join(pcm_parts))

            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].update(
                        status="completed",
                        full_wav_filename=full_name,
                        full_wav_url=f"/api/tts_wav?file={full_name}",
                        total_duration_sec=round(total_dur, 2),
                        total_gen_sec=round(time.time() - t_job, 2),
                        first_audio_latency_sec=first_latency,
                    )
        except Exception as exc:
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].update(status="error", error=f"CosyVoice v3.5 合成失败: {exc}")

    def _run_minimax_job(self, job_id: str, clauses: List[str], emotion_tag: str, speed: Optional[float]) -> None:
        t_job = time.time()
        cfg = self._minimax_cfg
        base_url = str(cfg.get("base_url", "https://api.minimaxi.com")).rstrip("/")
        api_key = str(cfg["api_key"]).strip()
        model = str(cfg.get("model", "speech-2.8-hd"))
        voice_id = str(cfg.get("voice_id", "")).strip()
        preset = dict(MINIMAX_EMOTION_PRESETS.get(emotion_tag, MINIMAX_EMOTION_PRESETS["calm"]))
        if speed is not None:
            preset["speed"] = float(speed)
        preset["voice_id"] = voice_id

        pcm_parts: List[bytes] = []
        sample_rate = 24000
        first_latency: Optional[float] = None
        total_dur = 0.0

        try:
            for idx, clause in enumerate(clauses):
                t_c = time.time()
                payload = {
                    "model": model,
                    "text": clause,
                    "stream": False,
                    "voice_setting": preset,
                    "audio_setting": {"sample_rate": sample_rate, "format": "wav", "channel": 1},
                }
                req = urllib.request.Request(
                    f"{base_url}/v1/t2a_v2",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    method="POST",
                )
                direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with direct_opener.open(req, timeout=60) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                audio_hex = (res.get("data") or {}).get("audio")
                if not audio_hex:
                    raise RuntimeError(f"MiniMax T2A returned no audio: {res}")
                wav_bytes = bytes.fromhex(audio_hex)
                wav_name = f"{job_id}_chunk_{idx:02d}.wav"
                wav_path = self.tts_out_dir / wav_name
                wav_path.write_bytes(wav_bytes)

                with wave.open(str(wav_path), "rb") as wf:
                    sample_rate = wf.getframerate()
                    frames = wf.readframes(wf.getnframes())
                    dur = wf.getnframes() / float(sample_rate)
                    pcm_parts.append(frames)
                total_dur += dur
                gen_sec = round(time.time() - t_c, 2)
                if first_latency is None:
                    first_latency = round(time.time() - t_job, 2)

                chunk_rec: Dict[str, Any] = {
                    "chunk_index": idx,
                    "clause_text": clause,
                    "wav_filename": wav_name,
                    "url": f"/api/tts_wav?file={wav_name}",
                    "duration_sec": round(dur, 2),
                    "chunk_gen_sec": gen_sec,
                }

                # 轨 A（MuseTalk v1.5）就绪时先完成该句口型渲染，再推送给前端确保 100% 音画同步播放
                if self.video_service is not None:
                    try:
                        vid_info = self.video_service.render_clause_video_sync(
                            wav_path, f"{job_id}_chunk_{idx:02d}.mp4", timeout_sec=45.0
                        )
                        if vid_info:
                            chunk_rec.update(vid_info)
                    except Exception:
                        pass

                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id]["ready_chunks"].append(chunk_rec)
                        self._jobs[job_id]["first_audio_latency_sec"] = first_latency

            full_name = f"{job_id}_full.wav"
            full_path = self.tts_out_dir / full_name
            with wave.open(str(full_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(b"".join(pcm_parts))

            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].update(
                        status="completed",
                        full_wav_filename=full_name,
                        full_wav_url=f"/api/tts_wav?file={full_name}",
                        total_duration_sec=round(total_dur, 2),
                        total_gen_sec=round(time.time() - t_job, 2),
                        first_audio_latency_sec=first_latency,
                    )
        except Exception as exc:
            with self._lock:
                if job_id in self._jobs:
                    self._jobs[job_id].update(status="error", error=str(exc))

    def submit_tts_job(
        self,
        text: str,
        emotion_tag: str = "calm",
        speed: Optional[float] = None,
    ) -> Dict[str, Any]:
        """提交分句流式合成任务，立即返回 job_id 供前端轮询首包切片播放。"""
        clauses = split_text_for_streaming_tts(text)
        if not clauses:
            raise ValueError("无可朗读的有效文本")

        with self._lock:
            job_id = uuid.uuid4().hex[:16]
            job_record: Dict[str, Any] = {
                "job_id": job_id,
                "status": "generating",
                "provider": self.active_provider,
                "emotion_tag": emotion_tag,
                "total_chunks": len(clauses),
                "clauses": clauses,
                "ready_chunks": [],
                "full_wav_url": None,
                "first_audio_latency_sec": None,
                "created_at": time.time(),
            }
            self._jobs[job_id] = job_record
            while len(self._jobs) > 80:
                self._jobs.popitem(last=False)

            if self.active_provider == "dashscope_cosyvoice" and self.is_dashscope_tts_ready():
                threading.Thread(
                    target=self._run_dashscope_cosyvoice_job,
                    args=(job_id, clauses, emotion_tag, speed),
                    daemon=True,
                ).start()
                return dict(job_record)

            if self.active_provider == "minimax" and self.is_minimax_ready():
                threading.Thread(
                    target=self._run_minimax_job,
                    args=(job_id, clauses, emotion_tag, speed),
                    daemon=True,
                ).start()
                return dict(job_record)

            if self._proc is None or self._proc.poll() is not None:
                self.start_warmup_async()
            if self._proc is None or self._proc.stdin is None:
                raise RuntimeError("本地 GPU 声纹运行环境尚未就绪")

            payload: Dict[str, Any] = {
                "op": "synthesize_clauses",
                "job_id": job_id,
                "clauses": clauses,
                "emotion_tag": emotion_tag,
            }
            if speed is not None:
                payload["speed"] = speed
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            return dict(job_record)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job, ensure_ascii=False)) if job else None

    def transcribe_mic_bytes(self, audio_bytes: bytes) -> str:
        """将浏览器上传的 WebM/WAV/OGG 语音字节流解码并用本地 Faster-Whisper 识别为简体中文。"""
        cmd = [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ]
        proc = subprocess.run(cmd, input=audio_bytes, capture_output=True, check=True)
        pcm16 = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0
        if len(pcm16) < 3200:
            return ""

        with self._asr_lock:
            if self._asr_model is None:
                asr_pkg = SHARED_MODELS_ROOT / "py_libs" / "asr-packages"
                if asr_pkg.exists() and str(asr_pkg) not in sys.path:
                    sys.path.insert(0, str(asr_pkg))
                from faster_whisper import WhisperModel  # type: ignore

                self._asr_model = WhisperModel(
                    "small",
                    device="cpu",
                    compute_type="int8",
                    download_root=str(SHARED_MODELS_ROOT / "whisper"),
                    local_files_only=True,
                    cpu_threads=6,
                )
            segs, _ = self._asr_model.transcribe(
                pcm16,
                language="zh",
                initial_prompt="以下是日常中文口语对话，请使用标准简体中文标点。",
                vad_filter=True,
                beam_size=3,
            )
            return "".join(s.text.strip() for s in segs).strip()

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._worker_state = "stopped"
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if getattr(self, "_err_file", None):
            try:
                self._err_file.close()
            except Exception:
                pass
