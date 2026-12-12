"""
双轨视频数字分身服务管理器 (VideoSynthesisService)：
- 轨 A（实时对话轨）：管理常驻 GPU MuseTalk v1.5 守护进程 (`video_worker_daemon.py`)，
  将每一句 MiniMax V2 语音实时驱动为 540x960 同步口型 MP4；
- 轨 B（高清离线轨）：按需拉起 LatentSync 1.6 (`render_latentsync_hq.py`) 导出 512 精修高清 MP4，
  导出期间自动暂停轨 A 释放 8GB 显存，导出完成后自动恢复轨 A 常驻。
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import subprocess
import threading
import time
import urllib.request
import uuid
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

from .config import SHARED_MODELS_ROOT, WORKSPACE_ROOT


class VideoSynthesisService:
    """管理轨 A（MuseTalk v1.5 实时守护进程）与轨 B（LatentSync 1.6 离线高清导出任务）。"""

    def __init__(self, agent_dir: Path, gpu_python: Optional[Path] = None, enable_local_realtime: bool = False) -> None:
        self.agent_dir = Path(agent_dir).resolve()
        self.enable_local_realtime = enable_local_realtime
        self.gpu_python = gpu_python or (WORKSPACE_ROOT / ".runtime" / "gpu-env" / "Scripts" / "python.exe")
        self.worker_script = WORKSPACE_ROOT / "AI数字分身制作skill" / "engine" / "video_worker_daemon.py"
        self.hq_script = WORKSPACE_ROOT / "AI数字分身制作skill" / "scripts" / "render_latentsync_hq.py"
        self.avatar_dir = self.agent_dir / "media" / "video_refs" / "musetalk_avatar_v15"
        idle_candidates = list(self.avatar_dir.glob("*idle_loop*.mp4")) if self.avatar_dir.is_dir() else []
        self.idle_video_path = idle_candidates[0] if idle_candidates else (self.avatar_dir / "idle_loop.mp4")
        poster_dir = self.agent_dir / "outputs" / "video_bakeoff_cloud"
        poster_candidates = list(poster_dir.glob("*frontal_ref*.jpg")) if poster_dir.is_dir() else []
        self.poster_image_path = poster_candidates[0] if poster_candidates else (poster_dir / "frontal_ref.jpg")
        vref_dir = self.agent_dir / "media" / "video_refs"
        ref_vid_candidates = list(vref_dir.glob("*ref_video*.mp4")) if vref_dir.is_dir() else []
        self.ref_video_path: Optional[Path] = ref_vid_candidates[0] if ref_vid_candidates else None
        self.realtime_out_dir = self.agent_dir / "outputs" / "realtime_video"
        self.hq_out_dir = self.agent_dir / "outputs" / "hq_video"
        self.realtime_out_dir.mkdir(parents=True, exist_ok=True)
        self.hq_out_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._render_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._err_file = None
        self._worker_state: str = "stopped"  # stopped / warming_up / ready / busy_hq / error
        self._worker_info: Dict[str, Any] = {}
        self._pending_reqs: Dict[str, Dict[str, Any]] = {}
        self._hq_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        atexit.register(self.shutdown)

    def set_active_era_assets(self, idle_path: str = "", poster_path: str = "") -> None:
        """按时间轴年代快照动态切换当前活跃的视频底板与云端高清参考照。"""
        with self._lock:
            if idle_path and Path(idle_path).is_file():
                self.idle_video_path = Path(idle_path)
            if poster_path and Path(poster_path).is_file():
                self.poster_image_path = Path(poster_path)

    def is_realtime_available(self) -> bool:
        return (
            self.gpu_python.is_file()
            and self.worker_script.is_file()
            and (self.avatar_dir / "latents.pt").is_file()
            and (SHARED_MODELS_ROOT / "video_common" / "video_backbones" / "musetalk" / "musetalkV15" / "unet.pth").is_file()
        )

    def _load_hq_config(self) -> Dict[str, Any]:
        for fname in ("video_config.json", "dashscope_config.json"):
            cfg_path = WORKSPACE_ROOT / ".runtime" / fname
            if cfg_path.is_file():
                try:
                    return json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                except Exception:
                    pass
        return {}

    def is_hq_available(self) -> bool:
        # 读取用户自选的轨 B 云端视频配置（优先 video_config.json，兼容 dashscope_config.json）
        cfg = self._load_hq_config()
        if str(cfg.get("provider") or "").strip().lower() == "none":
            return False
        key = str(cfg.get("api_key", "")).strip()
        return bool(key and not key.startswith("YOUR_"))

    def start_warmup_async(self) -> None:
        with self._lock:
            if not self.enable_local_realtime:
                self._worker_state = "cloud_only"
                return
            if self._worker_state == "busy_hq":
                return
            if self._proc is not None and self._proc.poll() is None:
                return
            if not self.is_realtime_available():
                self._worker_state = "unavailable"
                return
            self._worker_state = "warming_up"
            env = dict(os.environ)
            env.update(
                PYTHONUTF8="1",
                PYTHONIOENCODING="utf-8",
                TWIN_AGENT_DIR=str(self.agent_dir),
            )
            err_dir = WORKSPACE_ROOT / ".runtime"
            err_dir.mkdir(parents=True, exist_ok=True)
            self._err_file = open(err_dir / "video_worker.err.log", "w", encoding="utf-8")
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
                if etype == "video_worker_ready":
                    self._worker_state = "ready"
                    self._worker_info = evt
                elif etype == "startup_error":
                    self._worker_state = "error"
                    self._worker_info = evt
                elif etype in ("render_done", "render_error"):
                    rid = evt.get("req_id")
                    waiter = self._pending_reqs.get(rid)
                    if waiter is not None:
                        waiter["result"] = evt
                        waiter["event"].set()
        with self._lock:
            if self._proc is proc and self._worker_state != "busy_hq":
                self._worker_state = "stopped"

    def status(self) -> Dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if not alive and self._worker_state == "ready":
                self._worker_state = "stopped"
            return {
                "realtime_available": self.is_realtime_available(),
                "hq_available": self.is_hq_available(),
                "idle_video_url": "/api/video_idle" if self.idle_video_path.is_file() else None,
                "worker_state": self._worker_state,
                "worker_alive": alive,
                **self._worker_info,
            }

    def render_clause_video_sync(self, wav_path: Path, out_name: str, timeout_sec: float = 45.0) -> Optional[Dict[str, Any]]:
        """同步请求轨 A MuseTalk 渲染单句口型视频，供流式 TTS 回调逐句附加 video_url。"""
        with self._lock:
            if self._worker_state != "ready" or self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                return None

        out_mp4 = self.realtime_out_dir / out_name
        req_id = uuid.uuid4().hex[:12]
        wait_evt = threading.Event()
        with self._lock:
            self._pending_reqs[req_id] = {"event": wait_evt, "result": None}

        try:
            with self._render_lock:
                with self._lock:
                    if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                        return None
                    self._proc.stdin.write(
                        json.dumps({"op": "render_wav", "req_id": req_id, "wav_path": str(wav_path), "out_mp4": str(out_mp4)}, ensure_ascii=False)
                        + "\n"
                    )
                    self._proc.stdin.flush()
                if not wait_evt.wait(timeout=timeout_sec):
                    return None
                res = self._pending_reqs.get(req_id, {}).get("result") or {}
                if res.get("event") == "render_done" and out_mp4.is_file():
                    return {
                        "video_filename": out_name,
                        "video_url": f"/api/video_file?kind=realtime&file={out_name}",
                        "render_sec": res.get("render_sec"),
                        "n_frames": res.get("n_frames"),
                    }
                return None
        finally:
            with self._lock:
                self._pending_reqs.pop(req_id, None)

    def submit_hq_video_job(self, wav_path: Path, label: str = "") -> Dict[str, Any]:
        """提交轨 B（LatentSync 1.6）高清离线视频导出任务。"""
        if not self.is_hq_available():
            raise RuntimeError("LatentSync 1.6 离线高清引擎不可用")
        if not wav_path.is_file():
            raise FileNotFoundError(f"未找到音频文件: {wav_path}")

        job_id = uuid.uuid4().hex[:12]
        out_name = f"twin_hq_{job_id}.mp4"
        out_mp4 = self.hq_out_dir / out_name
        rec: Dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "label": label,
            "wav_path": str(wav_path),
            "video_filename": out_name,
            "video_url": None,
            "created_at": time.time(),
            "elapsed_sec": 0.0,
            "error": None,
        }
        with self._lock:
            self._hq_jobs[job_id] = rec
            while len(self._hq_jobs) > 30:
                self._hq_jobs.popitem(last=False)

        threading.Thread(target=self._run_hq_worker, args=(job_id, wav_path, out_mp4), daemon=True).start()
        return dict(rec)

    def _run_hq_worker(self, job_id: str, wav_path: Path, out_mp4: Path) -> None:
        """轨 B 云端渲染：调用阿里云百炼 Wan 3.0 双参考（720P，单次上限 25 秒防人脸漂移），零本机显存占用。"""
        t0 = time.time()
        with self._lock:
            self._hq_jobs[job_id]["status"] = "rendering"
            reply_text = str(self._hq_jobs[job_id].get("label", "")).strip()

        try:
            cfg = self._load_hq_config()
            if not cfg:
                raise FileNotFoundError("未找到视频模型配置（.runtime/video_config.json 或 .runtime/dashscope_config.json）")
            if str(cfg.get("provider") or "").strip().lower() == "none":
                raise RuntimeError("当前配置已关闭云端精品视频生成（provider=none）")
            api_mode = os.environ.get("TWIN_VIDEO_API_MODE", "").strip()
            if api_mode == "dashscope_standard":
                api_key = str(cfg.get("standard_api_key") or cfg["api_key"]).strip()
                tp_base = str(cfg.get("base_url") or "https://dashscope.aliyuncs.com").rstrip("/")
            else:
                api_key = str(cfg["api_key"]).strip()
                tp_base = str(cfg.get("token_plan_base_url") or cfg.get("base_url") or "https://token-plan.cn-beijing.maas.aliyuncs.com").rstrip("/")
            hq_model = str(os.environ.get("TWIN_VIDEO_MODEL") or cfg.get("hq_video_model") or cfg.get("model") or "wan3.0-video").strip()
            hq_resolution = str(cfg.get("hq_video_resolution") or cfg.get("resolution") or "720P").strip()

            ref_img = self.poster_image_path
            if not ref_img.is_file():
                ref_img = self.avatar_dir / "frames" / "00000.jpg"
            if not ref_img.is_file():
                raise FileNotFoundError(f"未找到人物高清正面参考图: {ref_img}")

            # 根据回复音频时长决定云端视频秒数：Wan 3.0 上限 25 秒（避免超长单镜头人脸漂移），并截取 <=15s 参考音频
            max_dur = 25 if "wan3" in hq_model else 20
            dur_sec = 6
            ref_wav_bytes = wav_path.read_bytes()
            try:
                with wave.open(str(wav_path), "rb") as wf:
                    sr = max(wf.getframerate(), 1)
                    n_frames = wf.getnframes()
                    raw_dur = n_frames / float(sr)
                    dur_sec = max(5, min(max_dur, int(round(raw_dur))))
                    max_ref_frames = int(min(15, dur_sec) * sr)
                    if n_frames > max_ref_frames:
                        import io
                        buf = io.BytesIO()
                        with wave.open(buf, "wb") as owf:
                            owf.setnchannels(wf.getnchannels())
                            owf.setsampwidth(wf.getsampwidth())
                            owf.setframerate(sr)
                            owf.writeframes(wf.readframes(max_ref_frames))
                        ref_wav_bytes = buf.getvalue()
            except Exception:
                dur_sec = 6

            wav_b64 = base64.b64encode(ref_wav_bytes).decode("ascii")
            wav_uri = f"data:audio/wav;base64,{wav_b64}"

            # 按视频秒数控制台词字数（约每秒 4.2 字），避免口型与音频脱节导致人脸漂移
            char_budget = max(20, int(dur_sec * 4.2))
            spoken_excerpt = reply_text[:char_budget]

            # 优先使用真实说话参考视频（reference_video），大幅提升动态口型与微表情神似度；无参考视频时回退参考图
            use_ref_video = self.ref_video_path is not None and self.ref_video_path.is_file()
            if use_ref_video:
                vid_b64 = base64.b64encode(self.ref_video_path.read_bytes()).decode("ascii")
                vid_uri = f"data:video/mp4;base64,{vid_b64}"
                prompt = (
                    f"严格保持参考视频中人物的真实相貌、五官比例、年龄感、皱纹、说话口型习惯、神态气质、穿着与室内背景完全不变，"
                    f"固定机位中景正面拍摄，人物面对镜头沉稳自然地说话，仅有自然真实的眨眼、微点头和口型开合，"
                    f"严禁五官变形、严禁夸张表情或变年轻，严格使用参考音频中的音色与语气说道："
                    f"“{spoken_excerpt}”"
                )
                media_list = [
                    {"type": "reference_video", "url": vid_uri},
                    {"type": "reference_audio", "url": wav_uri},
                ]
            else:
                img_b64 = base64.b64encode(ref_img.read_bytes()).decode("ascii")
                img_uri = f"data:image/jpeg;base64,{img_b64}"
                prompt = (
                    f"严格保持参考图中人物的真实相貌、五官比例、年龄感、皱纹、发型、穿着与室内背景完全不变，"
                    f"固定机位中景正面拍摄，人物面对镜头沉稳自然地说话，仅有轻微自然的眨眼、微点头和口型开合，"
                    f"严禁五官变形、严禁夸张表情或变年轻，严格使用参考音频中的音色与语气说道："
                    f"“{spoken_excerpt}”"
                )
                media_list = [
                    {"type": "reference_image", "url": img_uri},
                    {"type": "reference_audio", "url": wav_uri},
                ]

            payload = {
                "model": hq_model,
                "input": {
                    "prompt": prompt,
                    "media": media_list,
                },
                "parameters": {
                    "resolution": hq_resolution,
                    "duration": dur_sec,
                    "audio": True,
                },
            }

            direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(
                f"{tp_base}/api/v1/services/aigc/video-generation/video-synthesis",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "X-DashScope-Async": "enable",
                },
                method="POST",
            )
            with direct_opener.open(req, timeout=90) as resp:
                sub = json.loads(resp.read().decode("utf-8"))
            task_id = (sub.get("output") or {}).get("task_id")
            if not task_id:
                raise RuntimeError(f"{hq_model} 提交失败: {sub}")

            # 轮询云端任务直到 SUCCEEDED（reference_video 720P 渲染较慢，上限放宽至 720s）
            video_url = None
            while time.time() - t0 < 720:
                time.sleep(5)
                preq = urllib.request.Request(
                    f"{tp_base}/api/v1/tasks/{task_id}",
                    headers={"Authorization": f"Bearer {api_key}"},
                    method="GET",
                )
                with direct_opener.open(preq, timeout=30) as presp:
                    pd = json.loads(presp.read().decode("utf-8"))
                out = pd.get("output") or {}
                st = out.get("task_status", "UNKNOWN")
                if st == "SUCCEEDED":
                    video_url = out.get("video_url") or (out.get("results") or {}).get("video_url")
                    break
                if st in ("FAILED", "CANCELED"):
                    raise RuntimeError(f"{hq_model} 云端渲染失败: {pd}")

            if not video_url:
                raise RuntimeError(f"{hq_model} 云端渲染超时或未返回视频链接")

            with direct_opener.open(video_url, timeout=120) as vresp:
                out_mp4.write_bytes(vresp.read())
            with self._lock:
                self._hq_jobs[job_id].update(
                    status="completed",
                    video_url=f"/api/video_file?kind=hq&file={out_mp4.name}",
                    elapsed_sec=round(time.time() - t0, 1),
                )
        except Exception as exc:
            with self._lock:
                self._hq_jobs[job_id].update(
                    status="error",
                    error=str(exc),
                    elapsed_sec=round(time.time() - t0, 1),
                )

    def get_hq_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._hq_jobs.get(job_id)
            if not job:
                return None
            out = dict(job)
            if out["status"] in ("queued", "rendering"):
                out["elapsed_sec"] = round(time.time() - out["created_at"], 1)
            return out

    def _stop_realtime_proc(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._err_file:
            try:
                self._err_file.close()
            except Exception:
                pass
            self._err_file = None

    def shutdown(self) -> None:
        with self._lock:
            self._worker_state = "stopped"
        self._stop_realtime_proc()
