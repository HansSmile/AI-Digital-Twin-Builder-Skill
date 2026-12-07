"""
人格 Skill 与语言 Skill 存储及检索模块 (Persona & Language Store)。

与六维记忆库共用同一个 SQLite 数据库文件，按三层优先级管理人物灵魂与腔调：
1. 人格执念与矛盾例外表 (persona_quirks_overrides) -> 最高优先级 Override，专门存放反逻辑特质
   （例如：对环境卫生极度挑剔，但对某件常用随身物品却完全不介意）
2. 情境行为判例库 (persona_behavioral_cases)       -> Few-shot 真实反应判例（遇事怎么想、怎么说、怎么做）
3. 人格底层底色与三观库 (persona_core_traits)       -> 世界观、人生观、价值观、钝感/敏感度、遇到盲区的应对风格
4. 语言习惯规则与真实原话语料库 (language_style_rules & language_utterance_corpus)
   -> 支撑“认知与地道口语一体生成”，并提供禁用AI套话黑名单与多情绪干声映射。
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence


DEFAULT_FORBIDDEN_AI_PHRASES = [
    "总而言之",
    "综上所述",
    "首先，",
    "其次，",
    "最后，",
    "我非常理解你的感受",
    "作为一个AI",
    "作为人工智能",
    "从客观角度来看",
    "希望我的回答对你有帮助",
    "如果你还有其他问题",
]

BIOGRAPHICAL_LEAK_TERMS = (
    "父亲", "母亲", "老爸", "我妈", "我爸", "姥爷", "姥姥", "外公", "外婆", "姐姐", "阿姨",
    "大队", "书记", "小队", "姊妹", "九个", "生猪", "类风湿", "胃出血", "心梗", "长春", "北京",
    "旅游", "爬山", "小学", "休学", "结婚", "买房", "装修",
)


def _contains_biographical_facts(text: str) -> bool:
    return any(term in text for term in BIOGRAPHICAL_LEAK_TERMS)


VALID_IGNORANCE_COPING = (
    "honest_curious",        # 实事求是且好学（“我确实不知道，你给我讲讲呗？”）
    "uninterested_shift",    # 不感兴趣直接岔开（“我不懂这个，咱聊点别的吧”）
    "bluff_associate",       # 爱吹牛/啥都爱接两句（结合记忆里沾边的词胡侃两句）
    "pragmatic_dismiss",     # 实用主义轻视（“整那些虚头巴脑的有啥用，先把饭吃好”）
    "buddhist_life_bridge",  # 佛理/生活感悟嫁接派（坦承不懂专业术语，但顺着因果、缘分、心念或人生体悟接上两句）
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class PersonaLanguageBundle:
    """单轮交互拉取的人格与语言上下文包。"""

    persona_enabled: bool                  # 模式3/4为 True，模式1/2为 False
    core_traits: List[Dict[str, Any]]      # 仅在 persona_enabled=True 时填充
    matched_quirks: List[Dict[str, Any]]   # 命中的矛盾执念 Override（最高优先级）
    matched_cases: List[Dict[str, Any]]    # 命中的情境行为判例
    ignorance_coping_style: str            # 遇到认知盲区时的本能应对策略
    language_profile: Dict[str, Any]       # 始终填充（4种模式共享外在语言习惯）
    utterance_examples: List[Dict[str, Any]]  # 始终填充（按情绪/对象检索的真实原话切片）


class PersonaLanguageStore:
    """人格 Skill 与语言 Skill 存储及检索管理器。"""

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
        -- 1. 人格底层底色与三观库
        CREATE TABLE IF NOT EXISTS persona_core_traits (
            trait_id INTEGER PRIMARY KEY AUTOINCREMENT,
            dimension TEXT NOT NULL,             -- worldview / life_philosophy / values / temperament / ignorance_coping
            trait_title TEXT NOT NULL,
            description TEXT NOT NULL,
            immutable_level TEXT NOT NULL DEFAULT 'core_unchangeable', -- core_unchangeable / age_evolved
            applicable_age INTEGER DEFAULT NULL,
            coping_code TEXT DEFAULT '',         -- 若 dimension='ignorance_coping'，存 VALID_IGNORANCE_COPING 枚举
            source_id INTEGER DEFAULT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- 2. 矛盾、偏好与执念例外表（最高优先级 Override，防逻辑推演失真）
        CREATE TABLE IF NOT EXISTS persona_quirks_overrides (
            quirk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            general_illusion TEXT DEFAULT '',    -- 常人容易误判的标签（如"重度洁癖所以所有东西都干净"）
            actual_quirk_detail TEXT NOT NULL,   -- 真实反逻辑执念与双标细节
            reaction_instruction TEXT NOT NULL,  -- 聊到相关话题时的强制反应指令
            trigger_keywords_json TEXT NOT NULL DEFAULT '[]',
            priority INTEGER NOT NULL DEFAULT 100,
            source_id INTEGER DEFAULT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- 3. 情境-反应行为判例库（Few-shot 决策切片）
        CREATE TABLE IF NOT EXISTS persona_behavioral_cases (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            scenario_category TEXT NOT NULL,     -- 报喜 / 诉苦 / 意见不同 / 被纠正 / 花钱取舍 / 家务摩擦 / 日常闲聊
            interlocutor_relation TEXT DEFAULT '儿子',
            trigger_situation TEXT NOT NULL,
            first_instinct TEXT DEFAULT '',
            actual_words_example TEXT NOT NULL,
            decision_and_reason TEXT DEFAULT '',
            exception_condition TEXT DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            source_id INTEGER DEFAULT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );

        -- 4. 语言习惯总纲（单行配置表 id=1，4种模式通用）
        CREATE TABLE IF NOT EXISTS language_style_profile (
            profile_id INTEGER PRIMARY KEY CHECK (profile_id = 1),
            dialect_summary TEXT NOT NULL DEFAULT '',
            sentence_rhythm TEXT NOT NULL DEFAULT '',
            habitual_words_json TEXT NOT NULL DEFAULT '[]',
            modal_particles_json TEXT NOT NULL DEFAULT '[]',
            forbidden_ai_phrases_json TEXT NOT NULL DEFAULT '[]',
            addressing_rules_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL
        );

        -- 5. 真实原话语料切片库（按情绪与对象检索，支撑一体生成与多情绪干声匹配）
        CREATE TABLE IF NOT EXISTS language_utterance_corpus (
            utt_id INTEGER PRIMARY KEY AUTOINCREMENT,
            utterance_text TEXT NOT NULL,
            emotion_tag TEXT NOT NULL DEFAULT 'calm', -- calm / warm / laugh / nagging / sigh / firm
            interlocutor_relation TEXT DEFAULT '儿子',
            context_note TEXT DEFAULT '',
            prosody_notes TEXT DEFAULT '',       -- 停顿、重音、叹气等标注
            audio_clip_relpath TEXT DEFAULT '',  -- 关联的纯净干声切片路径（可选）
            tags_json TEXT NOT NULL DEFAULT '[]',
            source_id INTEGER DEFAULT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)
            row = conn.execute("SELECT profile_id FROM language_style_profile WHERE profile_id = 1").fetchone()
            if not row:
                conn.execute(
                    """
                    INSERT INTO language_style_profile
                    (profile_id, dialect_summary, sentence_rhythm, habitual_words_json,
                     modal_particles_json, forbidden_ai_phrases_json, addressing_rules_json, updated_at)
                    VALUES (1, '', '', '[]', '[]', ?, '{}', ?)
                    """,
                    (json.dumps(DEFAULT_FORBIDDEN_AI_PHRASES, ensure_ascii=False), _now_iso()),
                )

    # ------------------------------------------------------------------
    # 写入与配置方法
    # ------------------------------------------------------------------
    def add_core_trait(
        self,
        dimension: str,
        trait_title: str,
        description: str,
        immutable_level: str = "core_unchangeable",
        applicable_age: Optional[int] = None,
        coping_code: str = "",
        source_id: Optional[int] = None,
    ) -> int:
        if coping_code and coping_code not in VALID_IGNORANCE_COPING:
            raise ValueError(f"Invalid coping_code: {coping_code}")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO persona_core_traits
                (dimension, trait_title, description, immutable_level, applicable_age, coping_code, source_id, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (dimension, trait_title, description, immutable_level, applicable_age, coping_code, source_id, _now_iso()),
            )
            return int(cur.lastrowid)

    def add_quirk_override(
        self,
        title: str,
        actual_quirk_detail: str,
        reaction_instruction: str,
        trigger_keywords: Sequence[str],
        general_illusion: str = "",
        priority: int = 100,
        source_id: Optional[int] = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO persona_quirks_overrides
                (title, general_illusion, actual_quirk_detail, reaction_instruction,
                 trigger_keywords_json, priority, source_id, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    title,
                    general_illusion,
                    actual_quirk_detail,
                    reaction_instruction,
                    json.dumps(list(trigger_keywords), ensure_ascii=False),
                    priority,
                    source_id,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def add_behavioral_case(
        self,
        scenario_category: str,
        trigger_situation: str,
        actual_words_example: str,
        interlocutor_relation: str = "儿子",
        first_instinct: str = "",
        decision_and_reason: str = "",
        exception_condition: str = "",
        tags: Sequence[str] = (),
        source_id: Optional[int] = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO persona_behavioral_cases
                (scenario_category, interlocutor_relation, trigger_situation, first_instinct,
                 actual_words_example, decision_and_reason, exception_condition, tags_json, source_id, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    scenario_category,
                    interlocutor_relation,
                    trigger_situation,
                    first_instinct,
                    actual_words_example,
                    decision_and_reason,
                    exception_condition,
                    json.dumps(list(tags), ensure_ascii=False),
                    source_id,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def update_language_profile(
        self,
        dialect_summary: str,
        sentence_rhythm: str,
        habitual_words: Sequence[str] = (),
        modal_particles: Sequence[str] = (),
        forbidden_ai_phrases: Optional[Sequence[str]] = None,
        addressing_rules: Optional[Dict[str, str]] = None,
    ) -> None:
        phrases = list(forbidden_ai_phrases) if forbidden_ai_phrases is not None else DEFAULT_FORBIDDEN_AI_PHRASES
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE language_style_profile SET
                    dialect_summary = ?,
                    sentence_rhythm = ?,
                    habitual_words_json = ?,
                    modal_particles_json = ?,
                    forbidden_ai_phrases_json = ?,
                    addressing_rules_json = ?,
                    updated_at = ?
                WHERE profile_id = 1
                """,
                (
                    dialect_summary,
                    sentence_rhythm,
                    json.dumps(list(habitual_words), ensure_ascii=False),
                    json.dumps(list(modal_particles), ensure_ascii=False),
                    json.dumps(phrases, ensure_ascii=False),
                    json.dumps(addressing_rules or {}, ensure_ascii=False),
                    _now_iso(),
                ),
            )

    def add_utterance_example(
        self,
        utterance_text: str,
        emotion_tag: str = "calm",
        interlocutor_relation: str = "儿子",
        context_note: str = "",
        prosody_notes: str = "",
        audio_clip_relpath: str = "",
        tags: Sequence[str] = (),
        source_id: Optional[int] = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO language_utterance_corpus
                (utterance_text, emotion_tag, interlocutor_relation, context_note,
                 prosody_notes, audio_clip_relpath, tags_json, source_id, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    utterance_text,
                    emotion_tag,
                    interlocutor_relation,
                    context_note,
                    prosody_notes,
                    audio_clip_relpath,
                    json.dumps(list(tags), ensure_ascii=False),
                    source_id,
                    _now_iso(),
                ),
            )
            return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # 按模式检索人格与语言上下文
    # ------------------------------------------------------------------
    def retrieve_for_turn(
        self,
        persona_enabled: bool,
        query: str,
        target_emotion: str = "calm",
        interlocutor_relation: str = "儿子",
        max_utterances: int = 5,
        memory_enabled: bool = True,
    ) -> PersonaLanguageBundle:
        """
        - 语言习惯与原话语料：4种模式始终启用（但当 memory_enabled=False 即模式1/3时，严格剔除含家史生平专有事实的原句，仅保留纯日常腔调句，防止记忆借壳泄露！）。
        - 人格底色、矛盾执念 Override、行为判例：仅在模式 3 和模式 4 (persona_enabled=True) 时启用（且模式3下自动剥离往事回忆类判例！）。
        """
        with self._connect() as conn:
            lang_row = dict(
                conn.execute("SELECT * FROM language_style_profile WHERE profile_id = 1").fetchone()
            )
            utt_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM language_utterance_corpus WHERE is_active = 1"
                ).fetchall()
            ]

        if not memory_enabled:
            utt_rows = [
                u for u in utt_rows if not _contains_biographical_facts(u.get("utterance_text", ""))
            ]

        if not persona_enabled:
            # 模式 1 与 模式 2（去情绪化中性口吻外壳）：仅保留 calm 平实叙述句作为句式词汇参考，过滤笑嗔叹怒例句
            calm_rows = [u for u in utt_rows if u.get("emotion_tag") == "calm"]
            if calm_rows:
                utt_rows = calm_rows

        # 按情绪匹配度 + 对话关系匹配度排序挑选真实原话切片
        scored_utts: List[tuple[int, Dict[str, Any]]] = []
        for u in utt_rows:
            sc = 0
            if u.get("emotion_tag") == target_emotion:
                sc += 4
            if u.get("interlocutor_relation") == interlocutor_relation:
                sc += 3
            if memory_enabled and any(tok in u.get("utterance_text", "") for tok in query.split() if len(tok) >= 2):
                sc += 2
            scored_utts.append((sc, u))
        scored_utts.sort(key=lambda x: (x[0], x[1]["utt_id"]), reverse=True)
        selected_utts = [item[1] for item in scored_utts[:max_utterances]]

        if not persona_enabled:
            return PersonaLanguageBundle(
                persona_enabled=False,
                core_traits=[],
                matched_quirks=[],
                matched_cases=[],
                ignorance_coping_style="honest_curious",
                language_profile=lang_row,
                utterance_examples=selected_utts,
            )

        with self._connect() as conn:
            traits = [
                dict(r)
                for r in conn.execute("SELECT * FROM persona_core_traits WHERE is_active = 1").fetchall()
            ]
            quirks = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM persona_quirks_overrides WHERE is_active = 1 ORDER BY priority DESC"
                ).fetchall()
            ]
            cases = [
                dict(r)
                for r in conn.execute("SELECT * FROM persona_behavioral_cases WHERE is_active = 1").fetchall()
            ]

        if not memory_enabled:
            # 模式 3（无记忆纯人格模式）：剔除纯往事回忆判例与包含具体家史名词的原话示例，仅保留纯粹处事性格与生活习惯判例
            filtered_cases = []
            for c in cases:
                if "往事" in c.get("scenario_category", ""):
                    continue
                if _contains_biographical_facts(c.get("actual_words_example", "")) or _contains_biographical_facts(
                    c.get("trigger_situation", "")
                ):
                    continue
                filtered_cases.append(c)
            cases = filtered_cases

        q_lower = query.lower()
        matched_quirks: List[Dict[str, Any]] = []
        for q in quirks:
            kws = json.loads(q.get("trigger_keywords_json") or "[]")
            if any(kw.lower() in q_lower for kw in kws):
                matched_quirks.append(q)

        matched_cases: List[Dict[str, Any]] = []
        for c in cases:
            blob = f"{c['scenario_category']} {c['trigger_situation']} {c['tags_json']}"
            if any(ch in blob for ch in (query[:6], interlocutor_relation)) or any(
                kw in q_lower for kw in json.loads(c.get("tags_json") or "[]")
            ):
                matched_cases.append(c)
        if not matched_cases:
            matched_cases = cases[:3]

        coping_style = "honest_curious"
        for t in traits:
            if t.get("dimension") == "ignorance_coping" and t.get("coping_code"):
                coping_style = t["coping_code"]
                break

        return PersonaLanguageBundle(
            persona_enabled=True,
            core_traits=traits,
            matched_quirks=matched_quirks,
            matched_cases=matched_cases[:4],
            ignorance_coping_style=coping_style,
            language_profile=lang_row,
            utterance_examples=selected_utts,
        )
