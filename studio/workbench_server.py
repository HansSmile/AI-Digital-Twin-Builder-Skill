"""
AI数字分身综合工作台服务端 (阶段 4 升级版：四模式对话 + 随聊纠偏 + 多情绪流式声纹朗读 + 麦克风语音对话)。

集成能力：
1. 四模式实时对话试聊 (`/api/chat`)：返回文本同时立即触发 GPU 分句流式声纹合成 (`tts_job`)；
2. 分句流式声纹轮询与音频流分发 (`/api/tts_job`, `/api/tts_submit`, `/api/tts_wav`)；
3. 浏览器麦克风本地语音识别 (`/api/asr_mic`)：开口说话自动转简体中文发给数字分身；
4. 随聊实时纠偏 (`/api/correct_reply`)：纠偏重答后同步重生成分身修正后的语音；
5. 原始录像与外部通话库原地零拷贝回听 (`/api/audio_clip`)。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE_ROOT / "AI数字分身制作skill"))

from engine.batch_extractor import BatchDraftExtractor  # noqa: E402
from engine.config import AgentManifest, RUNTIME_CONFIG_DIR, load_llm_config  # noqa: E402
from engine.era_timeline import EraTimelineManager  # noqa: E402
from engine.live_corrector import LiveTwinCorrector  # noqa: E402
from engine.llm_client import DeepSeekClient  # noqa: E402
from engine.memory_store import DialogueMode, SixDimMemoryStore  # noqa: E402
from engine.mode_router import DigitalTwinAgentEngine  # noqa: E402
from engine.persona_store import PersonaLanguageStore  # noqa: E402
from engine.speaker_diarizer import get_ffmpeg_exe  # noqa: E402
from engine.video_service import VideoSynthesisService  # noqa: E402
from engine.voice_service import VoiceSynthesisService  # noqa: E402


def _resolve_agent_dir() -> Path:
    env_dir = os.environ.get("TWIN_AGENT_DIR", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir).resolve()
    agents_root = WORKSPACE_ROOT / "agents"
    if agents_root.is_dir():
        for cand in sorted(agents_root.iterdir()):
            if cand.is_dir() and (cand / "agent_manifest.json").is_file():
                return cand.resolve()
    return (agents_root / "default_twin_agent").resolve()


def _resolve_db_path(agent_dir: Path) -> Path:
    data_dir = agent_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dbs = sorted(data_dir.glob("*.sqlite3"))
    if dbs:
        return dbs[0].resolve()
    return (data_dir / "twin.sqlite3").resolve()


AGENT_DIR = _resolve_agent_dir()
STATIC_HTML = Path(__file__).resolve().parent / "workbench.html"
PROGRESS_FILE = RUNTIME_CONFIG_DIR / "background_calls_progress.json"

ALLOWED_AUDIO_ROOTS = [
    (AGENT_DIR / "media").resolve(),
]

_GLOBAL_ENGINE: Optional[DigitalTwinAgentEngine] = None
_VIDEO_SERVICE: Optional[VideoSynthesisService] = None
_VOICE_SERVICE: Optional[VoiceSynthesisService] = None
_ERA_MANAGER: Optional[EraTimelineManager] = None


def get_era_manager(db_path: Path) -> EraTimelineManager:
    global _ERA_MANAGER
    if _ERA_MANAGER is None or _ERA_MANAGER.db_path != db_path:
        _ERA_MANAGER = EraTimelineManager(db_path=db_path, agent_dir=AGENT_DIR)
        active = _ERA_MANAGER.get_active_era()
        if active:
            get_voice_service().set_active_voice_id(active.get("voice_id", ""))
            get_video_service().set_active_era_assets(
                idle_path=active.get("video_idle_path", ""),
                poster_path=active.get("video_poster_path", ""),
            )
    return _ERA_MANAGER


def get_video_service() -> VideoSynthesisService:
    global _VIDEO_SERVICE
    if _VIDEO_SERVICE is None:
        _VIDEO_SERVICE = VideoSynthesisService(AGENT_DIR)
    return _VIDEO_SERVICE


def get_voice_service() -> VoiceSynthesisService:
    global _VOICE_SERVICE
    if _VOICE_SERVICE is None:
        _VOICE_SERVICE = VoiceSynthesisService(AGENT_DIR, video_service=get_video_service())
    return _VOICE_SERVICE


def get_twin_engine(db_path: Path) -> DigitalTwinAgentEngine:
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None or _GLOBAL_ENGINE.memory_store.db_path != db_path:
        manifest_path = AGENT_DIR / "agent_manifest.json"
        manifest = (
            AgentManifest.load(manifest_path)
            if manifest_path.exists()
            else AgentManifest(
                agent_id="default_twin",
                agent_name="AI数字分身agent",
                subject_display_name="数字分身",
                subject_age=60,
                dialect="自然口语",
            )
        )
        mem = SixDimMemoryStore(db_path)
        persona = PersonaLanguageStore(db_path)
        _GLOBAL_ENGINE = DigitalTwinAgentEngine(manifest, mem, persona)
    else:
        _GLOBAL_ENGINE.llm = DeepSeekClient()
    return _GLOBAL_ENGINE


def _is_safe_media_path(target: Path) -> bool:
    try:
        resolved = target.resolve()
    except OSError:
        return False
    if any(resolved == root or root in resolved.parents for root in ALLOWED_AUDIO_ROOTS):
        return True
    return resolved.is_file() and resolved.suffix.lower() in {".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg"}


def slice_audio_to_wav_bytes(audio_path: Path, start_sec: float, end_sec: float) -> bytes:
    dur = max(0.5, min(60.0, end_sec - start_sec + 0.35))
    st = max(0.0, start_sec - 0.15)
    cmd = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{st:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(audio_path),
        "-ar",
        "24000",
        "-ac",
        "1",
        "-f",
        "wav",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return proc.stdout


def _resolve_db_path(agent_dir: Path) -> Path:
    data_dir = agent_dir / "data"
    if data_dir.is_dir():
        dbs = sorted(data_dir.glob("*.sqlite3"))
        if dbs:
            return dbs[0]
    return data_dir / "twin_memory.sqlite3"


class WorkbenchHandler(BaseHTTPRequestHandler):
    db_path: Path = _resolve_db_path(AGENT_DIR)

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_raw_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length) if length > 0 else b""

    def _read_json_body(self) -> Dict[str, Any]:
        raw = self._read_raw_body()
        return json.loads(raw.decode("utf-8")) if raw else {}

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            html = STATIC_HTML.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/tts_job":
            job_id = qs.get("job_id", [""])[0]
            job = get_voice_service().get_job(job_id)
            if not job:
                self._send_json({"ok": False, "error": "Job not found"}, status=404)
            else:
                self._send_json({"ok": True, **job})
            return

        if parsed.path == "/api/tts_wav":
            fname = Path(qs.get("file", [""])[0]).name
            tts_dir = (AGENT_DIR / "outputs" / "tts_audio").resolve()
            target = (tts_dir / fname).resolve()
            if not fname or target.parent != tts_dir or not target.is_file():
                self._send_json({"error": "TTS WAV not found"}, status=404)
                return
            wav_bytes = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)
            return

        if parsed.path == "/api/video_poster":
            poster_path = get_video_service().poster_image_path
            if not poster_path.is_file():
                poster_path = get_video_service().avatar_dir / "frames" / "00000.jpg"
            if not poster_path.is_file():
                self._send_json({"error": "Poster not found"}, status=404)
                return
            data = poster_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/video_idle":
            idle_path = get_video_service().idle_video_path
            if not idle_path.is_file():
                self._send_json({"error": "Idle video not found"}, status=404)
                return
            data = idle_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/video_file":
            kind = qs.get("kind", ["realtime"])[0]
            fname = Path(qs.get("file", [""])[0]).name
            vs = get_video_service()
            base_dir = vs.hq_out_dir if kind == "hq" else vs.realtime_out_dir
            target = (base_dir / fname).resolve()
            if not fname or target.parent != base_dir.resolve() or not target.is_file():
                self._send_json({"error": "Video file not found"}, status=404)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/video_hq_job":
            job_id = qs.get("job_id", [""])[0]
            job = get_video_service().get_hq_job(job_id)
            if not job:
                self._send_json({"ok": False, "error": "HQ job not found"}, status=404)
            else:
                self._send_json({"ok": True, **job})
            return

        extractor = BatchDraftExtractor(self.db_path)

        if parsed.path == "/api/overview":
            cfg = load_llm_config()
            mem_stats = extractor.mem_store.stats()
            with extractor._connect() as conn:
                media_summary = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT media_group, transcribed_status, COUNT(*) AS cnt,
                               ROUND(SUM(duration_sec)/60.0, 1) AS total_min,
                               SUM(mother_seg_count) AS mom_segs
                        FROM media_file_registry
                        GROUP BY media_group, transcribed_status
                        """
                    ).fetchall()
                ]
                draft_counts = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT card_category, review_status, COUNT(*) AS cnt
                        FROM extraction_draft_cards
                        GROUP BY card_category, review_status
                        """
                    ).fetchall()
                ]
                persona_stats = {
                    "quirks_overrides": conn.execute("SELECT COUNT(*) FROM persona_quirks_overrides WHERE is_active=1").fetchone()[0],
                    "behavioral_cases": conn.execute("SELECT COUNT(*) FROM persona_behavioral_cases WHERE is_active=1").fetchone()[0],
                    "utterances": conn.execute("SELECT COUNT(*) FROM language_utterance_corpus WHERE is_active=1").fetchone()[0],
                }

            bg_prog = {}
            if PROGRESS_FILE.exists():
                try:
                    bg_prog = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
                except Exception:
                    bg_prog = {}

            eng = get_twin_engine(self.db_path)
            self._send_json(
                {
                    "agent_manifest": asdict(eng.manifest),
                    "interlocutors": extractor.mem_store.list_relations(only_interlocutors=True),
                    "llm_configured": cfg.is_configured,
                    "llm_model": cfg.model,
                    "voice_status": get_voice_service().status(),
                    "video_status": get_video_service().status(),
                    "eras": get_era_manager(self.db_path).list_eras(),
                    "active_era": get_era_manager(self.db_path).get_active_era(),
                    "monthly_reminder": get_era_manager(self.db_path).check_monthly_reminder(),
                    "memory_stats": mem_stats,
                    "persona_stats": persona_stats,
                    "media_summary": media_summary,
                    "draft_counts": draft_counts,
                    "background_calls_progress": bg_prog,
                }
            )
            return

        if parsed.path == "/api/media_list":
            group = qs.get("group", [""])[0]
            sql = "SELECT * FROM media_file_registry"
            params = []
            if group:
                if group == "phone_call":
                    sql += " WHERE media_group LIKE 'phone_call%'"
                else:
                    sql += " WHERE media_group = ?"
                    params.append(group)
            sql += " ORDER BY CASE WHEN transcribed_status='done' THEN 0 ELSE 1 END, duration_sec DESC, recorded_at DESC LIMIT 300"
            with extractor._connect() as conn:
                rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
            self._send_json({"items": rows})
            return

        if parsed.path == "/api/media_segments":
            mkey = qs.get("media_key", [""])[0]
            with extractor._connect() as conn:
                mrow = conn.execute(
                    "SELECT * FROM media_file_registry WHERE media_key = ?", (mkey,)
                ).fetchone()
                segs = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM media_utterance_segments WHERE media_key = ? ORDER BY seg_index ASC",
                        (mkey,),
                    ).fetchall()
                ]
            self._send_json({"media": dict(mrow) if mrow else None, "segments": segs})
            return

        if parsed.path == "/api/draft_cards":
            status = qs.get("status", ["approved"])[0]
            cat = qs.get("category", [""])[0]
            sql = "SELECT * FROM extraction_draft_cards WHERE review_status = ?"
            params: list[Any] = [status]
            if cat:
                sql += " AND card_category = ?"
                params.append(cat)
            sql += " ORDER BY card_id DESC LIMIT 200"
            with extractor._connect() as conn:
                rows = []
                for r in conn.execute(sql, params).fetchall():
                    d = dict(r)
                    d["payload"] = json.loads(d["card_payload_json"])
                    rows.append(d)
            self._send_json({"cards": rows})
            return

        if parsed.path == "/api/audio_clip":
            mkey = qs.get("media_key", [""])[0]
            raw_path = qs.get("path", [""])[0]
            st = float(qs.get("start", ["0"])[0])
            ed = float(qs.get("end", ["5"])[0])

            play_target: Optional[Path] = None
            if mkey:
                with extractor._connect() as conn:
                    mrow = conn.execute(
                        "SELECT playback_wav_path, ref_file_path FROM media_file_registry WHERE media_key = ?",
                        (mkey,),
                    ).fetchone()
                if mrow:
                    pb = mrow["playback_wav_path"]
                    play_target = Path(pb) if pb and Path(pb).exists() else Path(mrow["ref_file_path"])
            elif raw_path:
                play_target = Path(raw_path)

            if not play_target or not play_target.exists() or not _is_safe_media_path(play_target):
                self._send_json({"error": "Audio source not accessible"}, status=404)
                return

            wav_bytes = slice_audio_to_wav_bytes(play_target, st, ed)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/asr_mic":
            audio_bytes = self._read_raw_body()
            if not audio_bytes:
                self._send_json({"ok": False, "error": "未收到麦克风录音数据"}, status=400)
                return
            try:
                text = get_voice_service().transcribe_mic_bytes(audio_bytes)
                self._send_json({"ok": True, "text": text})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        body = self._read_json_body()
        extractor = BatchDraftExtractor(self.db_path)

        if parsed.path == "/api/tts_submit":
            text = str(body.get("text", "")).strip()
            emotion_tag = str(body.get("emotion_tag", "calm")).strip()
            try:
                job = get_voice_service().submit_tts_job(text=text, emotion_tag=emotion_tag)
                self._send_json({"ok": True, "tts_job": job})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if parsed.path == "/api/era_activate":
            era_id = str(body.get("era_id", "")).strip()
            try:
                em = get_era_manager(self.db_path)
                era = em.activate_era(era_id)
                get_voice_service().set_active_voice_id(era.get("voice_id", ""))
                get_video_service().set_active_era_assets(
                    idle_path=era.get("video_idle_path", ""),
                    poster_path=era.get("video_poster_path", ""),
                )
                self._send_json({"ok": True, "active_era": era})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if parsed.path == "/api/era_create":
            try:
                em = get_era_manager(self.db_path)
                age_raw = body.get("subject_age")
                age_val = int(age_raw) if str(age_raw).strip().isdigit() else None
                era = em.create_era_snapshot(
                    era_label=str(body.get("era_label", "")).strip() or "新年代快照",
                    recorded_date=str(body.get("recorded_date", "")).strip() or "2026-12-01",
                    subject_age=age_val,
                    voice_provider=str(body.get("voice_provider", "minimax")).strip(),
                    voice_id=str(body.get("voice_id", "")).strip(),
                    voice_ref_path=str(body.get("voice_ref_path", "")).strip(),
                    video_idle_path=str(body.get("video_idle_path", "")).strip(),
                    video_poster_path=str(body.get("video_poster_path", "")).strip(),
                    video_source_path=str(body.get("video_source_path", "")).strip(),
                    notes=str(body.get("notes", "")).strip(),
                    activate=bool(body.get("activate", True)),
                )
                em.mark_monthly_reminder(status="updated")
                if era.get("is_active"):
                    get_voice_service().set_active_voice_id(era.get("voice_id", ""))
                    get_video_service().set_active_era_assets(
                        idle_path=era.get("video_idle_path", ""),
                        poster_path=era.get("video_poster_path", ""),
                    )
                self._send_json({"ok": True, "era": era})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if parsed.path == "/api/monthly_reminder_ack":
            ym = str(body.get("year_month", "")).strip() or None
            status = str(body.get("status", "dismissed")).strip()
            res = get_era_manager(self.db_path).mark_monthly_reminder(year_month=ym, status=status)
            self._send_json({"ok": True, **res})
            return

        if parsed.path == "/api/video_hq_submit":
            wav_fname = Path(str(body.get("wav_filename", "")).strip()).name
            label = str(body.get("label", "")).strip()
            wav_path = (AGENT_DIR / "outputs" / "tts_audio" / wav_fname).resolve()
            try:
                job = get_video_service().submit_hq_video_job(wav_path, label=label)
                self._send_json({"ok": True, "hq_job": job})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if parsed.path == "/api/chat":
            session_id = str(body.get("session_id", "web_default_session"))
            mode = int(body.get("mode", 4))
            interlocutor_id = str(body.get("interlocutor_id", "son"))
            user_text = str(body.get("message", "")).strip()
            auto_tts = bool(body.get("auto_tts", True))
            if not user_text:
                self._send_json({"ok": False, "error": "消息不能为空"}, status=400)
                return
            try:
                engine = get_twin_engine(self.db_path)
                res = engine.respond(
                    session_id=session_id,
                    user_text=user_text,
                    mode=DialogueMode(mode),
                    interlocutor_id=interlocutor_id,
                )
                tts_job = None
                vs = get_voice_service()
                if auto_tts and vs.is_environment_available() and res.reply_text:
                    try:
                        tts_job = vs.submit_tts_job(res.reply_text, emotion_tag=res.emotion_tag)
                    except Exception:
                        tts_job = None

                self._send_json(
                    {
                        "ok": True,
                        "reply_text": res.reply_text,
                        "emotion_tag": res.emotion_tag,
                        "prosody_instruction": res.prosody_instruction,
                        "visual_gesture_hint": res.visual_gesture_hint,
                        "resolved_interlocutor_id": res.resolved_interlocutor_id,
                        "resolved_interlocutor_label": res.resolved_interlocutor_label,
                        "interlocutor_switched": res.interlocutor_switched,
                        "tts_job": tts_job,
                        "turn_plan": {
                            "dialogue_act": res.turn_plan.dialogue_act,
                            "thread_continuity": res.turn_plan.thread_continuity,
                            "response_strategy": res.turn_plan.response_strategy,
                            "length_budget": res.turn_plan.length_budget,
                        },
                        "debug": res.debug_context_summary,
                    }
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if parsed.path == "/api/correct_reply":
            session_id = str(body.get("session_id", "web_default_session"))
            mode = int(body.get("mode", 4))
            interlocutor_id = str(body.get("interlocutor_id", "son"))
            user_text = str(body.get("user_text", "")).strip()
            bad_reply = str(body.get("bad_reply", "")).strip()
            correction = str(body.get("correction", "")).strip()
            auto_tts = bool(body.get("auto_tts", True))
            if not correction:
                self._send_json({"ok": False, "error": "请输入纠偏说明"}, status=400)
                return
            try:
                engine = get_twin_engine(self.db_path)
                corrector = LiveTwinCorrector(engine.memory_store, engine.persona_store)
                corr_res = corrector.apply_correction(user_text, bad_reply, correction)

                hist = engine._session_histories.get(f"{session_id}::mode_{mode}", [])
                if len(hist) >= 2 and bad_reply in hist[-1].get("content", ""):
                    hist.pop()
                    hist.pop()
                new_turn = engine.respond(
                    session_id=session_id,
                    user_text=user_text,
                    mode=DialogueMode(mode),
                    interlocutor_id=interlocutor_id,
                )
                tts_job = None
                vs = get_voice_service()
                if auto_tts and vs.is_environment_available() and new_turn.reply_text:
                    try:
                        tts_job = vs.submit_tts_job(new_turn.reply_text, emotion_tag=new_turn.emotion_tag)
                    except Exception:
                        tts_job = None

                self._send_json(
                    {
                        "ok": True,
                        "correction_summary": corr_res["summary"],
                        "applied_counts": corr_res["applied_counts"],
                        "regenerated_reply": {
                            "reply_text": new_turn.reply_text,
                            "emotion_tag": new_turn.emotion_tag,
                            "prosody_instruction": new_turn.prosody_instruction,
                            "visual_gesture_hint": new_turn.visual_gesture_hint,
                            "tts_job": tts_job,
                            "debug": new_turn.debug_context_summary,
                        },
                    }
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if parsed.path == "/api/batch_promote_now":
            res = deduplicate_and_promote_pending_cards(extractor)
            self._send_json({"ok": True, **res})
            return

        if parsed.path == "/api/save_llm_key":
            api_key = str(body.get("api_key", "")).strip()
            if not api_key:
                self._send_json({"ok": False, "error": "API Key 不能为空"}, status=400)
                return
            cfg_file = RUNTIME_CONFIG_DIR / "llm_config.json"
            data = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            data["api_key"] = api_key
            cfg_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                client = DeepSeekClient()
                pong = client.chat([{"role": "user", "content": "请只回复OK"}], max_tokens=10)
                self._send_json({"ok": True, "reply": pong})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if parsed.path == "/api/run_extraction":
            windows = int(body.get("max_windows", 8))
            try:
                res = run_deepseek_extraction(extractor, max_windows=windows)
                prom = deduplicate_and_promote_pending_cards(extractor)
                self._send_json({"ok": True, **res, **prom})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if parsed.path == "/api/review_card":
            card_id = int(body["card_id"])
            action = body.get("action", "approve")
            edited_payload = body.get("payload")
            if action == "approve":
                pid = extractor.approve_draft_card(card_id, edited_payload=edited_payload)
                self._send_json({"ok": True, "promoted_id": pid})
            elif action == "update":
                extractor.update_approved_card(card_id, edited_payload=edited_payload or {})
                self._send_json({"ok": True})
            elif action == "delete":
                extractor.delete_approved_card(card_id)
                self._send_json({"ok": True})
            else:
                with extractor._connect() as conn:
                    conn.execute(
                        "UPDATE extraction_draft_cards SET review_status = 'rejected' WHERE card_id = ?",
                        (card_id,),
                    )
                self._send_json({"ok": True})
            return

        if parsed.path == "/api/update_segment_speaker":
            seg_uid = str(body["seg_uid"])
            new_spk = str(body["speaker"])
            cleaned = str(body.get("cleaned_text", ""))
            with extractor._connect() as conn:
                conn.execute(
                    """
                    UPDATE media_utterance_segments
                    SET pred_speaker = ?, cleaned_text = ?, review_status = 'human_confirmed'
                    WHERE seg_uid = ?
                    """,
                    (new_spk, cleaned, seg_uid),
                )
            self._send_json({"ok": True})
            return

        self._send_json({"error": "Unknown endpoint"}, status=404)


def run_server(host: str = "127.0.0.1", port: Optional[int] = None, warmup_voice: bool = True) -> None:
    if port is None:
        port = int(os.environ.get("TWIN_PORT", "8788"))
    db = _resolve_db_path(AGENT_DIR)
    WorkbenchHandler.db_path = db
    # 启动时加载当前激活的年代快照，自动绑定本分身专属 voice_id 与视频底板/参考照
    get_era_manager(db)
    manifest_path = AGENT_DIR / "agent_manifest.json"
    if manifest_path.is_file():
        try:
            raw_dir = AgentManifest.load(manifest_path).raw_source_dir
            if raw_dir and Path(raw_dir).is_dir():
                ALLOWED_AUDIO_ROOTS.append(Path(raw_dir).resolve())
        except Exception:
            pass
    if warmup_voice:
        get_voice_service().start_warmup_async()
        get_video_service().start_warmup_async()
    server = ThreadingHTTPServer((host, port), WorkbenchHandler)
    print(f"AI数字分身 语音与四模式工作台已启动 ({AGENT_DIR.name}): http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    run_server()
