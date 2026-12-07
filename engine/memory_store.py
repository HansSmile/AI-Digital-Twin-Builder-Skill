"""
六维人物记忆存储引擎 (6D Memory Store) 与跨模式防污染协议实现。

六个子库严格对应架构定义：
(1) mem_self_facts            : 人物本体事实库（本体亲身参与的真实经历、阅读/学习过程等）
(2) mem_relations &           : 人物关系图谱及相关人物事实库（未亲历但知晓的他人事实，强制携带 epistemic_source 获知途径）
    mem_related_person_facts
(3) mem_spatiotemporal        : 人物所处的时空环境信息（知晓但未亲历的时代/地域背景，含体感深度 awareness_depth）
(4) mem_personal_knowledge    : 人物本体知识库（知识与技能本身，强制携带当前掌握/遗忘度 proficiency_now）
(5) mem_twin_interactions     : 分身交互信息库（保存全部4种模式对话，按跨模式防污染协议隔离召回）
(6) mem_ignorance_boundaries  : 认知盲区库（明确未知的领域与触发词，供模式2和模式4拦截通识幻觉）

附加机制：
- source_materials            : 原始音视频/文档/访谈素材溯源表
- pending_memory_promotions   : 对话中发现的纠错或新往事待审收件箱（人工确认后方可晋升进本体库）
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence


class DialogueMode(IntEnum):
    """AI 数字分身的 4 种交互模式。"""

    PURE_LLM = 1              # 模式1：纯LLM + 人物语言/声音/形象外壳
    LLM_PLUS_MEMORY = 2       # 模式2：LLM + 6维人物记忆（无记忆不编造，不含个性化情绪偏执）
    LLM_PLUS_PERSONA = 3      # 模式3：LLM + 人格Skill（通识知识 + 鲜明性格三观，无具体往事包袱）
    FULL_TWIN = 4             # 模式4：LLM + 6维人物记忆 + 人格Skill（完整数字分身复刻）


VALID_CERTAINTY = ("self_verified", "family_supplement", "auto_draft")
VALID_AWARENESS_DEPTH = ("heard_name_only", "daily_life_felt", "closely_followed")
VALID_PROFICIENCY_NOW = ("mastered_active", "roughly_remember", "learned_but_forgotten")


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _tokenize_keywords(query: str) -> List[str]:
    """轻量级中文/英文关键词切分：保留原短语与2字以上滑动片段，兼顾无外置分词依赖的精确与模糊召回。"""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in query.strip())
    raw_parts = [p for p in cleaned.split() if p]
    tokens: List[str] = []
    for part in raw_parts:
        if part not in tokens:
            tokens.append(part)
        # 对中文连续串补充 2~3 字切片提高召回率
        if any("\u4e00" <= c <= "\u9fff" for c in part) and len(part) > 2:
            for width in (3, 2):
                for idx in range(len(part) - width + 1):
                    sub = part[idx : idx + width]
                    if sub not in tokens:
                        tokens.append(sub)
    return tokens[:24]


@dataclass
class MemoryRecallBundle:
    """单轮交互按当前模式检索出的记忆上下文包。"""

    mode: DialogueMode
    memory_enabled: bool
    interlocutor_profile: Optional[Dict[str, Any]]
    self_facts: List[Dict[str, Any]]
    related_person_facts: List[Dict[str, Any]]
    spatiotemporal_contexts: List[Dict[str, Any]]
    personal_knowledge: List[Dict[str, Any]]
    ignorance_hits: List[Dict[str, Any]]
    interaction_memories: List[Dict[str, Any]]

    @property
    def has_biographical_or_knowledge_hit(self) -> bool:
        return bool(
            self.self_facts
            or self.related_person_facts
            or self.spatiotemporal_contexts
            or self.personal_knowledge
        )


class SixDimMemoryStore:
    """六维人物记忆 SQLite 存储与按模式隔离检索引擎。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        ddl = """
        -- 0. 原始素材溯源表
        CREATE TABLE IF NOT EXISTS source_materials (
            source_id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_type TEXT NOT NULL,           -- video / audio / photo / document / interview_card / chat_correction
            file_path TEXT DEFAULT '',
            start_sec REAL DEFAULT NULL,
            end_sec REAL DEFAULT NULL,
            speaker TEXT DEFAULT '',
            raw_transcript TEXT DEFAULT '',
            verified_status TEXT NOT NULL DEFAULT 'auto_draft',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        -- (1) 人物本体事实库：本体亲身参与的经历、事件、阅读/学习的过程
        CREATE TABLE IF NOT EXISTS mem_self_facts (
            fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            event_summary TEXT NOT NULL,
            detailed_narrative TEXT DEFAULT '',
            time_period TEXT DEFAULT '',         -- 如 "1985年前后"、"10岁左右"
            age_at_event INTEGER DEFAULT NULL,
            location TEXT DEFAULT '',
            participants_json TEXT NOT NULL DEFAULT '[]',
            emotional_imprint TEXT DEFAULT '',   -- 提起此事的情绪印记（如骄傲、委屈、曾因此激烈争吵）
            certainty TEXT NOT NULL DEFAULT 'self_verified',
            source_id INTEGER REFERENCES source_materials(source_id) ON DELETE SET NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        -- (2a) 人物关系图谱
        CREATE TABLE IF NOT EXISTS mem_relations (
            person_id TEXT PRIMARY KEY,          -- 如 "son", "maternal_grandfather"
            name TEXT NOT NULL,
            relation_to_self TEXT NOT NULL,      -- 如 "儿子"、"外公"、"老伴"
            preferred_address TEXT DEFAULT '',   -- 本体对他的称呼（如乳名、"大宝"）
            reverse_address TEXT DEFAULT '',     -- 他对本体的称呼（如"妈"）
            intimacy_level INTEGER NOT NULL DEFAULT 3, -- 1(陌生)~5(至亲)
            attitude_and_boundary TEXT DEFAULT '',     -- 对他的态度、护短/严厉策略与说话边界
            is_interlocutor INTEGER NOT NULL DEFAULT 0,
            notes TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        );

        -- (2b) 相关人物事实库：本体【未亲身参与】但知晓的相关人物经历（如"外公读过私塾"）
        CREATE TABLE IF NOT EXISTS mem_related_person_facts (
            rel_fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL REFERENCES mem_relations(person_id) ON DELETE CASCADE,
            fact_summary TEXT NOT NULL,
            detailed_notes TEXT DEFAULT '',
            time_period TEXT DEFAULT '',
            epistemic_source TEXT NOT NULL,      -- 【关键防失真补丁】获知途径，如"听我妈年轻时讲过"
            certainty TEXT NOT NULL DEFAULT 'self_verified',
            source_id INTEGER REFERENCES source_materials(source_id) ON DELETE SET NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- (3) 人物所处的时空环境信息：知晓但未亲历的时代/外部事件
        CREATE TABLE IF NOT EXISTS mem_spatiotemporal (
            ctx_id INTEGER PRIMARY KEY AUTOINCREMENT,
            era_or_year TEXT NOT NULL,           -- 如 "1976年"、"2008年"
            self_age_approx INTEGER DEFAULT NULL,
            region_scope TEXT NOT NULL DEFAULT 'national', -- local / national / global
            event_or_environment TEXT NOT NULL,  -- 如 "美国发生次贷金融危机"
            awareness_depth TEXT NOT NULL DEFAULT 'heard_name_only', -- heard_name_only / daily_life_felt / closely_followed
            personal_impression TEXT DEFAULT '', -- 本体视角下的主观印象（区别于百科词条）
            source_id INTEGER REFERENCES source_materials(source_id) ON DELETE SET NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- (4) 人物本体知识库：知识与技能本身（区别于学习经历）
        CREATE TABLE IF NOT EXISTS mem_personal_knowledge (
            know_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,              -- book_literature / academic_subject / life_skill / health / hobby
            topic_name TEXT NOT NULL,            -- 如 "《简爱》"、"微积分"、"家庭地面清洁诀窍"
            knowledge_content TEXT NOT NULL,     -- 她实际掌握或残留记得的知识要点
            proficiency_now TEXT NOT NULL DEFAULT 'roughly_remember', -- 【关键防失真补丁】mastered_active / roughly_remember / learned_but_forgotten
            learned_period TEXT DEFAULT '',
            source_id INTEGER REFERENCES source_materials(source_id) ON DELETE SET NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- (5) 分身交互信息库：4种模式的全部对话记录与提取出的对方近况事实
        CREATE TABLE IF NOT EXISTS mem_twin_interactions (
            turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            date_label TEXT NOT NULL,            -- YYYY-MM-DD 便于直接生成"在xx年xx月xx日聊天中提到"
            interlocutor_id TEXT NOT NULL,       -- 如 "son"
            dialogue_mode INTEGER NOT NULL CHECK (dialogue_mode IN (1, 2, 3, 4)),
            speaker_role TEXT NOT NULL CHECK (speaker_role IN ('interlocutor', 'twin')),
            utterance_text TEXT NOT NULL,
            extracted_user_facts_json TEXT NOT NULL DEFAULT '[]', -- 对方在话语中透露的真实近况
            dialogue_act TEXT DEFAULT '',
            emotion_snapshot_json TEXT NOT NULL DEFAULT '{}'
        );

        -- (6) 认知盲区库：本体明确不懂、不关注或超出时代/认知范围的领域
        CREATE TABLE IF NOT EXISTS mem_ignorance_boundaries (
            boundary_id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain_name TEXT NOT NULL,
            boundary_type TEXT NOT NULL DEFAULT 'education_limit', -- era_limit / education_limit / zero_interest / unfamiliar_slang
            keywords_json TEXT NOT NULL DEFAULT '[]',
            description TEXT DEFAULT '',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- 7. 纠错与新往事待审晋升收件箱
        CREATE TABLE IF NOT EXISTS pending_memory_promotions (
            promo_id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_store TEXT NOT NULL,          -- self_facts / related_person_facts / spatiotemporal / personal_knowledge / ignorance
            proposed_payload_json TEXT NOT NULL,
            from_turn_id INTEGER REFERENCES mem_twin_interactions(turn_id) ON DELETE SET NULL,
            reason TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
            created_at TEXT NOT NULL,
            reviewed_at TEXT DEFAULT NULL
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    # ------------------------------------------------------------------
    # 写入接口（各子库）
    # ------------------------------------------------------------------
    def register_source(
        self,
        source_type: str,
        file_path: str = "",
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        speaker: str = "",
        raw_transcript: str = "",
        verified_status: str = "auto_draft",
        notes: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO source_materials
                (source_type, file_path, start_sec, end_sec, speaker, raw_transcript, verified_status, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (source_type, file_path, start_sec, end_sec, speaker, raw_transcript, verified_status, notes, _now_iso()),
            )
            return int(cur.lastrowid)

    def add_self_fact(
        self,
        title: str,
        event_summary: str,
        detailed_narrative: str = "",
        time_period: str = "",
        age_at_event: Optional[int] = None,
        location: str = "",
        participants: Sequence[str] = (),
        emotional_imprint: str = "",
        certainty: str = "self_verified",
        source_id: Optional[int] = None,
        tags: Sequence[str] = (),
    ) -> int:
        if certainty not in VALID_CERTAINTY:
            raise ValueError(f"Invalid certainty: {certainty}")
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mem_self_facts
                (title, event_summary, detailed_narrative, time_period, age_at_event, location,
                 participants_json, emotional_imprint, certainty, source_id, tags_json, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    title,
                    event_summary,
                    detailed_narrative,
                    time_period,
                    age_at_event,
                    location,
                    json.dumps(list(participants), ensure_ascii=False),
                    emotional_imprint,
                    certainty,
                    source_id,
                    json.dumps(list(tags), ensure_ascii=False),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def upsert_relation(
        self,
        person_id: str,
        name: str,
        relation_to_self: str,
        preferred_address: str = "",
        reverse_address: str = "",
        intimacy_level: int = 3,
        attitude_and_boundary: str = "",
        is_interlocutor: bool = False,
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mem_relations
                (person_id, name, relation_to_self, preferred_address, reverse_address,
                 intimacy_level, attitude_and_boundary, is_interlocutor, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(person_id) DO UPDATE SET
                    name = excluded.name,
                    relation_to_self = excluded.relation_to_self,
                    preferred_address = excluded.preferred_address,
                    reverse_address = excluded.reverse_address,
                    intimacy_level = excluded.intimacy_level,
                    attitude_and_boundary = excluded.attitude_and_boundary,
                    is_interlocutor = excluded.is_interlocutor,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    person_id,
                    name,
                    relation_to_self,
                    preferred_address,
                    reverse_address,
                    intimacy_level,
                    attitude_and_boundary,
                    1 if is_interlocutor else 0,
                    notes,
                    _now_iso(),
                ),
            )

    def add_related_person_fact(
        self,
        person_id: str,
        fact_summary: str,
        epistemic_source: str,
        detailed_notes: str = "",
        time_period: str = "",
        certainty: str = "self_verified",
        source_id: Optional[int] = None,
        tags: Sequence[str] = (),
    ) -> int:
        if not epistemic_source or not epistemic_source.strip():
            raise ValueError("相关人物未亲历事实必须填写 epistemic_source（获知途径，如'听母亲讲过'）")
        if certainty not in VALID_CERTAINTY:
            raise ValueError(f"Invalid certainty: {certainty}")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mem_related_person_facts
                (person_id, fact_summary, detailed_notes, time_period, epistemic_source,
                 certainty, source_id, tags_json, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    person_id,
                    fact_summary,
                    detailed_notes,
                    time_period,
                    epistemic_source.strip(),
                    certainty,
                    source_id,
                    json.dumps(list(tags), ensure_ascii=False),
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def add_spatiotemporal_context(
        self,
        era_or_year: str,
        event_or_environment: str,
        self_age_approx: Optional[int] = None,
        region_scope: str = "national",
        awareness_depth: str = "heard_name_only",
        personal_impression: str = "",
        source_id: Optional[int] = None,
        tags: Sequence[str] = (),
    ) -> int:
        if awareness_depth not in VALID_AWARENESS_DEPTH:
            raise ValueError(f"Invalid awareness_depth: {awareness_depth}")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mem_spatiotemporal
                (era_or_year, self_age_approx, region_scope, event_or_environment,
                 awareness_depth, personal_impression, source_id, tags_json, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    era_or_year,
                    self_age_approx,
                    region_scope,
                    event_or_environment,
                    awareness_depth,
                    personal_impression,
                    source_id,
                    json.dumps(list(tags), ensure_ascii=False),
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def add_personal_knowledge(
        self,
        category: str,
        topic_name: str,
        knowledge_content: str,
        proficiency_now: str = "roughly_remember",
        learned_period: str = "",
        source_id: Optional[int] = None,
        tags: Sequence[str] = (),
    ) -> int:
        if proficiency_now not in VALID_PROFICIENCY_NOW:
            raise ValueError(f"Invalid proficiency_now: {proficiency_now}")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mem_personal_knowledge
                (category, topic_name, knowledge_content, proficiency_now, learned_period,
                 source_id, tags_json, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    category,
                    topic_name,
                    knowledge_content,
                    proficiency_now,
                    learned_period,
                    source_id,
                    json.dumps(list(tags), ensure_ascii=False),
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def add_ignorance_boundary(
        self,
        domain_name: str,
        keywords: Sequence[str],
        boundary_type: str = "education_limit",
        description: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mem_ignorance_boundaries
                (domain_name, boundary_type, keywords_json, description, is_active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (
                    domain_name,
                    boundary_type,
                    json.dumps(list(keywords), ensure_ascii=False),
                    description,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def log_interaction_turn(
        self,
        session_id: str,
        interlocutor_id: str,
        dialogue_mode: DialogueMode | int,
        speaker_role: str,
        utterance_text: str,
        extracted_user_facts: Sequence[str] = (),
        dialogue_act: str = "",
        emotion_snapshot: Optional[Dict[str, Any]] = None,
        explicit_date_label: Optional[str] = None,
    ) -> int:
        """
        将任意模式（1~4）下的单条对话存入 (5) 分身交互信息库，强制携带模式与发言人角色标签。
        """
        mode_val = int(DialogueMode(dialogue_mode))
        if speaker_role not in ("interlocutor", "twin"):
            raise ValueError(f"Invalid speaker_role: {speaker_role}")
        now = datetime.now().astimezone()
        date_str = explicit_date_label or now.strftime("%Y-%m-%d")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mem_twin_interactions
                (session_id, timestamp, date_label, interlocutor_id, dialogue_mode,
                 speaker_role, utterance_text, extracted_user_facts_json, dialogue_act, emotion_snapshot_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now.isoformat(timespec="seconds"),
                    date_str,
                    interlocutor_id,
                    mode_val,
                    speaker_role,
                    utterance_text,
                    json.dumps(list(extracted_user_facts), ensure_ascii=False),
                    dialogue_act,
                    json.dumps(emotion_snapshot or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def propose_memory_promotion(
        self,
        target_store: str,
        proposed_payload: Dict[str, Any],
        from_turn_id: Optional[int] = None,
        reason: str = "",
    ) -> int:
        """将聊天中用户纠正或补充的真实往事放入待审收件箱，避免直接污染本体事实库。"""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO pending_memory_promotions
                (target_store, proposed_payload_json, from_turn_id, reason, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (
                    target_store,
                    json.dumps(proposed_payload, ensure_ascii=False),
                    from_turn_id,
                    reason,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def approve_promotion(self, promo_id: int) -> int:
        """审核通过后，将收件箱中的卡片正式晋升写入对应的本体库。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_memory_promotions WHERE promo_id = ? AND status = 'pending'",
                (promo_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Pending promotion {promo_id} not found")
            payload = json.loads(row["proposed_payload_json"])
            store = row["target_store"]

        if store == "self_facts":
            new_id = self.add_self_fact(**payload)
        elif store == "related_person_facts":
            new_id = self.add_related_person_fact(**payload)
        elif store == "spatiotemporal":
            new_id = self.add_spatiotemporal_context(**payload)
        elif store == "personal_knowledge":
            new_id = self.add_personal_knowledge(**payload)
        elif store == "ignorance":
            new_id = self.add_ignorance_boundary(**payload)
        else:
            raise ValueError(f"Unsupported target_store: {store}")

        with self._connect() as conn:
            conn.execute(
                "UPDATE pending_memory_promotions SET status = 'approved', reviewed_at = ? WHERE promo_id = ?",
                (_now_iso(), promo_id),
            )
        return new_id

    # ------------------------------------------------------------------
    # 检索与跨模式防污染召回接口
    # ------------------------------------------------------------------
    def get_relation(self, person_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mem_relations WHERE person_id = ?", (person_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_relations(self, only_interlocutors: bool = False) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            sql = "SELECT * FROM mem_relations"
            if only_interlocutors:
                sql += " WHERE is_interlocutor = 1"
            sql += " ORDER BY intimacy_level DESC, person_id ASC"
            return [dict(r) for r in conn.execute(sql).fetchall()]

    def recall_interaction_memories(
        self,
        target_mode: DialogueMode | int,
        interlocutor_id: str,
        query: str = "",
        exclude_session_id: Optional[str] = None,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        """
        核心跨模式防污染召回协议：
        - 模式 1（纯LLM）：不跨会话召回人物交互记忆（返回空列表，仅使用当前会话上下文）。
        - 模式 3（LLM+人格）：仅允许召回【对方透露的事实 (speaker_role='interlocutor')】，不带历史往事包袱，也绝不召回模式1/3的超纲回复。
        - 模式 2 & 模式 4（挂载真实记忆）：
            1) 对方说的话（speaker_role='interlocutor'）：4种模式下透露的近况均可召回，并附带聊天日期溯源；
            2) 分身自己回的话（speaker_role='twin'）：【严格限定 dialogue_mode IN (2, 4)】，彻底屏蔽模式1和模式3下借分身之口说出的通识超纲内容！
        """
        mode = DialogueMode(target_mode)
        if mode == DialogueMode.PURE_LLM:
            return []

        tokens = _tokenize_keywords(query) if query else []
        sql = "SELECT * FROM mem_twin_interactions WHERE interlocutor_id = ?"
        params: List[Any] = [interlocutor_id]

        if exclude_session_id:
            sql += " AND session_id != ?"
            params.append(exclude_session_id)

        if mode == DialogueMode.LLM_PLUS_PERSONA:
            sql += " AND speaker_role = 'interlocutor'"
        else:
            # 模式 2 与 模式 4：允许对方所有模式下的近况陈述 + 仅限模式 2/4 的分身自身发言
            sql += " AND (speaker_role = 'interlocutor' OR (speaker_role = 'twin' AND dialogue_mode IN (2, 4)))"

        sql += " ORDER BY turn_id DESC LIMIT 100"

        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

        scored: List[tuple[int, Dict[str, Any]]] = []
        for r in rows:
            text_blob = f"{r['utterance_text']} {r['extracted_user_facts_json']}"
            score = sum(2 for tok in tokens if tok in text_blob)
            if not tokens or score > 0:
                r["provenance_citation"] = (
                    f"在 {r['date_label']} 的聊天中，"
                    + ("对方提到" if r["speaker_role"] == "interlocutor" else "你曾回应过")
                )
                scored.append((score, r))

        scored.sort(key=lambda item: (item[0], item[1]["turn_id"]), reverse=True)
        return [item[1] for item in scored[:limit]]

    def recall_for_turn(
        self,
        mode: DialogueMode | int,
        interlocutor_id: str,
        query: str,
        current_session_id: Optional[str] = None,
        top_k: int = 5,
    ) -> MemoryRecallBundle:
        """
        根据当前对话模式（1~4）统一拉取本轮所需的 6 维记忆切片。
        - 模式 1 和 模式 3：不挂载本体生平、相关人物事实、时空背景、个人知识库与认知盲区。
        - 模式 2 和 模式 4：完整检索 6 维记忆与认知盲区。
        """
        mode_enum = DialogueMode(mode)
        interlocutor = self.get_relation(interlocutor_id)
        interactions = self.recall_interaction_memories(
            target_mode=mode_enum,
            interlocutor_id=interlocutor_id,
            query=query,
            exclude_session_id=current_session_id,
            limit=top_k,
        )

        if mode_enum in (DialogueMode.PURE_LLM, DialogueMode.LLM_PLUS_PERSONA):
            return MemoryRecallBundle(
                mode=mode_enum,
                memory_enabled=False,
                interlocutor_profile=interlocutor if mode_enum == DialogueMode.LLM_PLUS_PERSONA else None,
                self_facts=[],
                related_person_facts=[],
                spatiotemporal_contexts=[],
                personal_knowledge=[],
                ignorance_hits=[],
                interaction_memories=interactions,
            )

        tokens = _tokenize_keywords(query)

        with self._connect() as conn:
            self_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM mem_self_facts WHERE is_active = 1").fetchall()
            ]
            rel_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT f.*, r.name AS person_name, r.relation_to_self
                    FROM mem_related_person_facts f
                    JOIN mem_relations r ON f.person_id = r.person_id
                    WHERE f.is_active = 1
                    """
                ).fetchall()
            ]
            ctx_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM mem_spatiotemporal WHERE is_active = 1").fetchall()
            ]
            know_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM mem_personal_knowledge WHERE is_active = 1").fetchall()
            ]
            ign_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM mem_ignorance_boundaries WHERE is_active = 1").fetchall()
            ]

        def _rank(rows: List[Dict[str, Any]], fields: Sequence[str]) -> List[Dict[str, Any]]:
            if not tokens:
                return rows[:top_k]
            hits: List[tuple[int, Dict[str, Any]]] = []
            for row in rows:
                haystack = " ".join(str(row.get(f, "")) for f in fields)
                sc = sum(2 if len(t) >= 2 else 1 for t in tokens if t in haystack)
                if sc > 0:
                    hits.append((sc, row))
            hits.sort(key=lambda x: x[0], reverse=True)
            return [h[1] for h in hits[:top_k]]

        ignorance_hits: List[Dict[str, Any]] = []
        q_lower = query.lower()
        for row in ign_rows:
            kws = json.loads(row.get("keywords_json") or "[]")
            if any(kw.lower() in q_lower for kw in kws) or any(
                t in row.get("domain_name", "") for t in tokens if len(t) >= 2
            ):
                ignorance_hits.append(row)

        return MemoryRecallBundle(
            mode=mode_enum,
            memory_enabled=True,
            interlocutor_profile=interlocutor,
            self_facts=_rank(
                self_rows,
                ("title", "event_summary", "detailed_narrative", "time_period", "location", "tags_json"),
            ),
            related_person_facts=_rank(
                rel_rows,
                ("person_name", "relation_to_self", "fact_summary", "detailed_notes", "tags_json"),
            ),
            spatiotemporal_contexts=_rank(
                ctx_rows,
                ("era_or_year", "event_or_environment", "personal_impression", "tags_json"),
            ),
            personal_knowledge=_rank(
                know_rows,
                ("category", "topic_name", "knowledge_content", "tags_json"),
            ),
            ignorance_hits=ignorance_hits,
            interaction_memories=interactions,
        )

    def stats(self) -> Dict[str, int]:
        """统计各子库当前有效记录数。"""
        tables = (
            "source_materials",
            "mem_self_facts",
            "mem_relations",
            "mem_related_person_facts",
            "mem_spatiotemporal",
            "mem_personal_knowledge",
            "mem_twin_interactions",
            "mem_ignorance_boundaries",
            "pending_memory_promotions",
        )
        counts: Dict[str, int] = {}
        with self._connect() as conn:
            for tbl in tables:
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                counts[tbl] = int(cnt)
        return counts
