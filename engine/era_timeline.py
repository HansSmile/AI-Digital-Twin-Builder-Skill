"""
人物时间轴年代快照与每月 1 号素材更新提醒引擎 (EraTimelineManager)。

核心设计：
1. 永不覆盖历史训练成果：每次根据新素材重新复刻声音、更换形象底板或微调模型，
   均按真实时间轴（如 2026年10月·60岁、2030年05月·64岁、或回溯补录 1995年·29岁）归档为独立快照；
2. 跨 50 年自由时空切换：一键切换至任意人生阶段快照，实时联动切换当前声纹（voice_id / 权重）与形象底板（视频/参考照）；
3. 每月 1 号例行进化提醒：每月 1 号（或当月尚未确认时）自动提醒用户是否补充新素材并启动新一轮声音/形象迭代训练。
"""

from __future__ import annotations

import contextlib
import datetime
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class EraTimelineManager:
    """管理单个数字分身跨越数十年的声音/形象年代快照与每月 1 号提醒状态。"""

    def __init__(self, db_path: Path, agent_dir: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.agent_dir = Path(agent_dir).resolve()
        self.eras_root = self.agent_dir / "media" / "era_snapshots"
        self.eras_root.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._ensure_default_era()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS twin_era_snapshots (
                    era_id TEXT PRIMARY KEY,
                    era_label TEXT NOT NULL,
                    recorded_date TEXT NOT NULL,
                    subject_age INTEGER,
                    voice_provider TEXT DEFAULT 'minimax',
                    voice_id TEXT DEFAULT '',
                    voice_ref_path TEXT DEFAULT '',
                    video_idle_path TEXT DEFAULT '',
                    video_poster_path TEXT DEFAULT '',
                    video_source_path TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    is_active INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS monthly_reminder_log (
                    year_month TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def _ensure_default_era(self) -> None:
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM twin_era_snapshots").fetchone()[0]
            if cnt > 0:
                return
            idle_mp4 = self.agent_dir / "media" / "video_refs" / "idle_loop.mp4"
            poster_jpg = self.agent_dir / "media" / "video_refs" / "frontal_ref.jpg"
            src_mp4 = self.agent_dir / "media" / "video_refs" / "source.mp4"
            master_wav = self.agent_dir / "media" / "voice_refs" / "voice_master.wav"
            today = datetime.date.today().isoformat()

            conn.execute(
                """
                INSERT INTO twin_era_snapshots (
                    era_id, era_label, recorded_date, subject_age,
                    voice_provider, voice_id, voice_ref_path,
                    video_idle_path, video_poster_path, video_source_path,
                    notes, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    f"era_{today[:7].replace('-', '_')}_init",
                    f"{today[:7].replace('-', '年')}月 · 初始建档版",
                    today,
                    None,
                    "minimax",
                    "",
                    str(master_wav) if master_wav.is_file() else "",
                    str(idle_mp4) if idle_mp4.is_file() else "",
                    str(poster_jpg) if poster_jpg.is_file() else "",
                    str(src_mp4) if src_mp4.is_file() else "",
                    "初始时间轴年代快照，可在收集新素材并重训后按时间轴追加新年代。",
                ),
            )

    def list_eras(self) -> List[Dict[str, Any]]:
        """按时间轴正序返回所有人生阶段快照（支持跨越50年）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM twin_era_snapshots ORDER BY recorded_date ASC, created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_active_era(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM twin_era_snapshots WHERE is_active = 1 ORDER BY recorded_date DESC LIMIT 1"
            ).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT * FROM twin_era_snapshots ORDER BY recorded_date DESC LIMIT 1"
                ).fetchone()
            return dict(row) if row else None

    def activate_era(self, era_id: str) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM twin_era_snapshots WHERE era_id = ?", (era_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"未找到年代快照: {era_id}")
            conn.execute("UPDATE twin_era_snapshots SET is_active = 0")
            conn.execute("UPDATE twin_era_snapshots SET is_active = 1 WHERE era_id = ?", (era_id,))
            return dict(
                conn.execute("SELECT * FROM twin_era_snapshots WHERE era_id = ?", (era_id,)).fetchone()
            )

    def create_era_snapshot(
        self,
        *,
        era_label: str,
        recorded_date: str,
        subject_age: Optional[int] = None,
        voice_provider: str = "minimax",
        voice_id: str = "",
        voice_ref_path: str = "",
        video_idle_path: str = "",
        video_poster_path: str = "",
        video_source_path: str = "",
        notes: str = "",
        activate: bool = True,
    ) -> Dict[str, Any]:
        """按时间轴创建并归档一个新的声音/形象年代快照，绝不覆盖旧年代。"""
        safe_date = recorded_date.strip().replace("/", "-")
        age_part = f"_age{subject_age}" if subject_age is not None else ""
        base_id = f"era_{safe_date[:7].replace('-', '_')}{age_part}"
        era_id = base_id

        with self._connect() as conn:
            suffix = 1
            while conn.execute("SELECT 1 FROM twin_era_snapshots WHERE era_id = ?", (era_id,)).fetchone():
                suffix += 1
                era_id = f"{base_id}_v{suffix}"

            # 继承当前活跃年代未显式替换的资产路径
            active = self.get_active_era() or {}
            snap_dir = self.eras_root / era_id
            snap_dir.mkdir(parents=True, exist_ok=True)

            if activate:
                conn.execute("UPDATE twin_era_snapshots SET is_active = 0")

            conn.execute(
                """
                INSERT INTO twin_era_snapshots (
                    era_id, era_label, recorded_date, subject_age,
                    voice_provider, voice_id, voice_ref_path,
                    video_idle_path, video_poster_path, video_source_path,
                    notes, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    era_id,
                    era_label.strip(),
                    safe_date,
                    subject_age,
                    voice_provider or active.get("voice_provider", "minimax"),
                    voice_id or active.get("voice_id", ""),
                    voice_ref_path or active.get("voice_ref_path", ""),
                    video_idle_path or active.get("video_idle_path", ""),
                    video_poster_path or active.get("video_poster_path", ""),
                    video_source_path or active.get("video_source_path", ""),
                    notes.strip(),
                    1 if activate else 0,
                ),
            )
            # 同步写入该年代文件夹的独立元数据清单，便于跨50年离线备份迁移
            row = dict(conn.execute("SELECT * FROM twin_era_snapshots WHERE era_id = ?", (era_id,)).fetchone())
            (snap_dir / "era_manifest.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            return row

    def check_monthly_reminder(self, today: Optional[datetime.date] = None) -> Dict[str, Any]:
        """
        每月 1 号（以及当月尚未处理/忽略的首次打开）触发素材更新与重训提醒。
        """
        now_d = today or datetime.date.today()
        ym = now_d.strftime("%Y-%m")
        is_first_day = (now_d.day == 1)

        with self._connect() as conn:
            row = conn.execute(
                "SELECT status, updated_at FROM monthly_reminder_log WHERE year_month = ?", (ym,)
            ).fetchone()

        handled_status = row["status"] if row else None
        # 每月1号必然提醒；若本月尚未处理且已过1号（用户1号当天没开软件，比如7号打开），同样补发一次本月例行提醒
        should_remind = handled_status is None
        return {
            "year_month": ym,
            "today": now_d.isoformat(),
            "is_first_day_of_month": is_first_day,
            "should_remind": should_remind,
            "handled_status": handled_status,
            "message": (
                f"📅 每月1号素材进化提醒（{now_d.year}年{now_d.month}月）："
                f"是否已收集新的人物本体语音、照片或录像？可用新素材重新复刻声音与形象，"
                f"并按时间轴保存为新年代快照（保留全部历史年代，支持跨50年随时回溯切换）。"
            ),
        }

    def mark_monthly_reminder(self, year_month: Optional[str] = None, status: str = "dismissed") -> Dict[str, Any]:
        ym = year_month or datetime.date.today().strftime("%Y-%m")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO monthly_reminder_log (year_month, status, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(year_month) DO UPDATE SET status=excluded.status, updated_at=CURRENT_TIMESTAMP
                """,
                (ym, status),
            )
        return {"year_month": ym, "status": status}
