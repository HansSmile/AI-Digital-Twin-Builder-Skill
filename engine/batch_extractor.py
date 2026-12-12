"""
DeepSeek 云端大模型批量结构化萃取管线 (Batch Memory, Persona & Language Extractor)。

输入：已完成说话人声纹分离（人物本体 vs 对话人）的时间窗对话切片（来自录像或电话录音）。
输出：按六维记忆规范、三层人格规范与语言原话规范生成的结构化候选卡片，存入 `extraction_draft_cards`
待审队列（附带精确原文件引用路径与起止秒数，支持一键回听原声并审核入库）。
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .llm_client import DeepSeekClient
from .memory_store import SixDimMemoryStore
from .persona_store import PersonaLanguageStore


EXTRACTION_SYSTEM_PROMPT = """你是一位资深的传记整理专家与 AI 数字分身架构师。
你将阅读一段经过自动语音识别（ASR）和声纹说话人区分的真实对话片段（来自『人物本体』的访谈录像或日常真实通话录音）。
请注意：原始语音转写可能存在同音错别字，请结合上下文与人物方言习惯先在脑中还原真实语义，但对人物特有的口语词汇、语序、语气词务必原汁原味保留！

请从这段对话中提取有价值的数字分身资产卡片（没有对应内容的类别请返回空数组，宁缺毋滥，严禁脱离材料脑补）：

1. `self_facts`（(1) 人物本体亲历事实：仅限人物本体亲身经历过的事件、生活过程、就医/工作/出游经历）：
   - `title`: 简短标题
   - `event_summary`: 事实摘要（修正明显同音错字后的准确表述）
   - `time_period`: 发生时期或年龄（如 "年轻时"、"2026年11月"）
   - `emotional_imprint`: 人物本体谈及此事时的情绪色彩（如 "心酸感慨"、"自豪欣慰"、"着急叮嘱"）

2. `related_person_facts`（(2) 人物关系及相关人物未亲历事实：人物本体提到的亲友关系，或本人未亲身参与但知晓的长辈/亲友经历）：
   - `person_id`: 英文简写ID（如 "maternal_grandfather", "father", "mother_of_subject", "sister", "son"）
   - `person_name`: 称呼（如 "父亲"、"姐姐"、"配偶"）
   - `relation_to_self`: 与人物本体的关系（如 "父亲"、"母亲"、"姐姐"、"儿子"、"配偶"）
   - `is_self_participated`: 布尔值（若人物本体未亲身参与该事件填 false）
   - `fact_summary`: 关于该人物的事实描述
   - `epistemic_source`: 获知途径（必填！如 "人物在录像口述中回忆长辈早年经历" 或 "听家人讲过"）

3. `spatiotemporal`（(3) 所处时空与时代背景：提到的时代大环境、当地社会风貌、物价或外部大事件）：
   - `era_or_year`: 年代（如 "七八十年代农村大队时期"）
   - `event_or_environment`: 环境或时代事件描述
   - `awareness_depth`: "daily_life_felt" | "heard_name_only" | "closely_followed"
   - `personal_impression`: 人物本体视角下的主观感受

4. `personal_knowledge`（(4) 人物本体知识与生活技能：做菜、持家、养生、工作业务、读过的书等知识内容本身）：
   - `category`: "life_skill" | "health" | "book_literature" | "academic_subject" | "hobby"
   - `topic_name`: 技能或知识点名称
   - `knowledge_content`: 人物本体掌握的具体经验或理解
   - `proficiency_now`: "mastered_active" | "roughly_remember" | "learned_but_forgotten"

5. `quirks_overrides`（最高优先级：反逻辑偏好、固执执念、双标细节或特殊生活习惯）：
   - `title`: 执念或特殊习惯标题
   - `actual_quirk_detail`: 具体表现细节
   - `reaction_instruction`: 当数字分身聊到此类话题时应如何反应
   - `trigger_keywords`: 触发关键词数组

6. `behavioral_cases`（情境-反应行为判例：展现人物本体说话办事逻辑、家人互动方式的真实回合）：
   - `scenario_category`: "日常叮嘱" | "报喜" | "诉苦" | "意见不同" | "被纠正" | "花钱取舍" | "家庭往事感慨"
   - `trigger_situation`: 当时对方问了什么或发生了什么情境
   - `first_instinct`: 人物本体第一反应关注什么
   - `actual_words_example`: 人物本体代表性的原话表达（修正明显ASR同音错字，保留口头禅和半句话节奏）
   - `decision_and_reason`: 其背后的价值判断或顾虑

7. `utterance_examples`（语言 Skill 真实原话语料切片：极具人物本人说话神韵与方言口语特色的金句或日常接话）：
   - `utterance_text`: 修正明显ASR错别字但100%保留本人语序、语气词与口头禅的原话
   - `emotion_tag`: "calm" | "warm" | "laugh" | "nagging" | "sigh" | "firm"
   - `context_note`: 说话时的情境简述
   - `prosody_notes`: 语速、停顿（如开头带“哎呀”、“嗯……”）、重音特征

请严格输出单个 JSON 对象，顶层键固定为上述 7 个英文键名。"""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class BatchDraftExtractor:
    """管理媒体转写段落索引表与 DeepSeek 批量萃取待审卡片队列。"""

    def __init__(self, db_path: Path, llm_client: Optional[DeepSeekClient] = None) -> None:
        self.db_path = Path(db_path)
        self.mem_store = SixDimMemoryStore(self.db_path)
        self.persona_store = PersonaLanguageStore(self.db_path)
        self.llm = llm_client or DeepSeekClient()
        self._init_staging_tables()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_staging_tables(self) -> None:
        ddl = """
        -- 媒体文件引用登记表（支持外部大目录原地引用不复制）
        CREATE TABLE IF NOT EXISTS media_file_registry (
            media_key TEXT PRIMARY KEY,          -- sha256 前16位或唯一标识
            media_group TEXT NOT NULL,           -- video_interview / phone_call
            file_name TEXT NOT NULL,
            ref_file_path TEXT NOT NULL,         -- 原始文件绝对路径（原地引用，不拷贝）
            playback_wav_path TEXT DEFAULT '',   -- 若已有24k音轨则关联，否则为空走FFmpeg实时流
            recorded_at TEXT DEFAULT '',         -- 从文件名或元数据解析的真实录制时间
            duration_sec REAL DEFAULT 0.0,
            segment_count INTEGER DEFAULT 0,
            mother_seg_count INTEGER DEFAULT 0,
            transcribed_status TEXT NOT NULL DEFAULT 'pending', -- pending / done / skipped_empty
            extracted_status TEXT NOT NULL DEFAULT 'pending',   -- pending / done / skipped
            created_at TEXT NOT NULL
        );

        -- 带声纹说话人分数的逐句转写段表
        CREATE TABLE IF NOT EXISTS media_utterance_segments (
            seg_uid TEXT PRIMARY KEY,
            media_key TEXT NOT NULL REFERENCES media_file_registry(media_key) ON DELETE CASCADE,
            seg_index INTEGER NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            raw_asr_text TEXT NOT NULL,
            cleaned_text TEXT DEFAULT '',
            pred_speaker TEXT NOT NULL,          -- mother / son_interviewer / other_or_uncertain / too_short
            mother_sim REAL DEFAULT 0.0,
            other_sim REAL DEFAULT 0.0,
            review_status TEXT NOT NULL DEFAULT 'auto_diarized' -- auto_diarized / human_confirmed
        );

        -- DeepSeek 批量萃取出的待审数字分身资产卡片队列
        CREATE TABLE IF NOT EXISTS extraction_draft_cards (
            card_id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_key TEXT NOT NULL,
            source_file_path TEXT NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            card_category TEXT NOT NULL,         -- self_facts / related_person_facts / spatiotemporal / personal_knowledge / quirks_overrides / behavioral_cases / utterance_examples
            card_payload_json TEXT NOT NULL,
            evidence_excerpt TEXT DEFAULT '',
            review_status TEXT NOT NULL DEFAULT 'pending_review' CHECK (review_status IN ('pending_review', 'approved', 'rejected')),
            promoted_record_id INTEGER DEFAULT NULL,
            created_at TEXT NOT NULL,
            reviewed_at TEXT DEFAULT NULL
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    def extract_window_to_drafts(
        self,
        media_key: str,
        source_file_path: str,
        window_segments: List[Dict[str, Any]],
        media_context_label: str = "",
    ) -> int:
        """对一段包含人物本体发言的连续对话时间窗调用 DeepSeek，生成结构化待审卡片。"""
        if not window_segments:
            return 0
        start_sec = float(window_segments[0]["start_sec"])
        end_sec = float(window_segments[-1]["end_sec"])

        lines = [f"素材来源说明：{media_context_label}（起止秒：{start_sec:.1f}s - {end_sec:.1f}s）", "对话逐句记录："]
        for seg in window_segments:
            spk_map = {
                "subject": "【人物本体】",
                "mother": "【人物本体】",
                "son_interviewer": "【对话人/提问者】",
                "other_or_uncertain": "【通话对方/待确认】",
                "too_short": "【短音】",
            }
            spk_label = spk_map.get(seg["pred_speaker"], f"【{seg['pred_speaker']}】")
            txt = seg.get("cleaned_text") or seg["raw_asr_text"]
            lines.append(f"[{seg['start_sec']:.1f}s-{seg['end_sec']:.1f}s] {spk_label}(声纹相似度:{seg.get('mother_sim', 0):.2f}): {txt}")

        transcript_block = "\n".join(lines)
        result = self.llm.chat_json(
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": transcript_block},
            ],
            temperature=0.3,
            max_tokens=2000,
        )

        categories = (
            "self_facts",
            "related_person_facts",
            "spatiotemporal",
            "personal_knowledge",
            "quirks_overrides",
            "behavioral_cases",
            "utterance_examples",
        )
        inserted = 0
        now = _now_iso()
        with self._connect() as conn:
            for cat in categories:
                items = result.get(cat) or []
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict) or not item:
                        continue
                    conn.execute(
                        """
                        INSERT INTO extraction_draft_cards
                        (media_key, source_file_path, start_sec, end_sec, card_category,
                         card_payload_json, evidence_excerpt, review_status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_review', ?)
                        """,
                        (
                            media_key,
                            source_file_path,
                            start_sec,
                            end_sec,
                            cat,
                            json.dumps(item, ensure_ascii=False),
                            transcript_block[:600],
                            now,
                        ),
                    )
                    inserted += 1
        return inserted

    def approve_draft_card(self, card_id: int, edited_payload: Optional[Dict[str, Any]] = None) -> int:
        """在工作台中点击‘确认入库’后，将待审卡片正式写入对应的六维记忆或人格/语言正式表。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM extraction_draft_cards WHERE card_id = ?", (card_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Draft card {card_id} not found")
            cat = row["card_category"]
            payload = edited_payload if edited_payload is not None else json.loads(row["card_payload_json"])
            src_path = row["source_file_path"]
            s_sec, e_sec = float(row["start_sec"]), float(row["end_sec"])

        src_id = self.mem_store.register_source(
            source_type="audio_or_video_segment",
            file_path=src_path,
            start_sec=s_sec,
            end_sec=e_sec,
            speaker="mother",
            raw_transcript=row["evidence_excerpt"],
            verified_status="self_verified",
        )

        promoted_id = 0
        if cat == "self_facts":
            promoted_id = self.mem_store.add_self_fact(
                title=payload.get("title", "个人经历"),
                event_summary=payload.get("event_summary", ""),
                time_period=payload.get("time_period", ""),
                emotional_imprint=payload.get("emotional_imprint", ""),
                certainty="self_verified",
                source_id=src_id,
            )
        elif cat == "related_person_facts":
            pid = payload.get("person_id") or "relative_auto"
            pname = payload.get("person_name") or pid
            rel = payload.get("relation_to_self") or "亲友"
            self.mem_store.upsert_relation(person_id=pid, name=pname, relation_to_self=rel)
            if payload.get("is_self_participated") is True:
                promoted_id = self.mem_store.add_self_fact(
                    title=f"与{pname}相关的经历",
                    event_summary=payload.get("fact_summary", ""),
                    participants=[pname],
                    certainty="self_verified",
                    source_id=src_id,
                )
            else:
                promoted_id = self.mem_store.add_related_person_fact(
                    person_id=pid,
                    fact_summary=payload.get("fact_summary", ""),
                    epistemic_source=payload.get("epistemic_source") or "本人访谈/通话录音中提及",
                    certainty="self_verified",
                    source_id=src_id,
                )
        elif cat == "spatiotemporal":
            depth = payload.get("awareness_depth", "daily_life_felt")
            if depth not in ("heard_name_only", "daily_life_felt", "closely_followed"):
                depth = "daily_life_felt"
            promoted_id = self.mem_store.add_spatiotemporal_context(
                era_or_year=payload.get("era_or_year", "过往年代"),
                event_or_environment=payload.get("event_or_environment", ""),
                awareness_depth=depth,
                personal_impression=payload.get("personal_impression", ""),
                source_id=src_id,
            )
        elif cat == "personal_knowledge":
            prof = payload.get("proficiency_now", "mastered_active")
            if prof not in ("mastered_active", "roughly_remember", "learned_but_forgotten"):
                prof = "roughly_remember"
            promoted_id = self.mem_store.add_personal_knowledge(
                category=payload.get("category", "life_skill"),
                topic_name=payload.get("topic_name", "经验技能"),
                knowledge_content=payload.get("knowledge_content", ""),
                proficiency_now=prof,
                source_id=src_id,
            )
        elif cat == "quirks_overrides":
            promoted_id = self.persona_store.add_quirk_override(
                title=payload.get("title", "个人特殊偏好"),
                actual_quirk_detail=payload.get("actual_quirk_detail", ""),
                reaction_instruction=payload.get("reaction_instruction", "按真实习惯自然回应"),
                trigger_keywords=payload.get("trigger_keywords") or [payload.get("title", "习惯")],
                source_id=src_id,
            )
        elif cat == "behavioral_cases":
            promoted_id = self.persona_store.add_behavioral_case(
                scenario_category=payload.get("scenario_category", "日常闲聊"),
                trigger_situation=payload.get("trigger_situation", ""),
                actual_words_example=payload.get("actual_words_example", ""),
                first_instinct=payload.get("first_instinct", ""),
                decision_and_reason=payload.get("decision_and_reason", ""),
                source_id=src_id,
            )
        elif cat == "utterance_examples":
            promoted_id = self.persona_store.add_utterance_example(
                utterance_text=payload.get("utterance_text", ""),
                emotion_tag=payload.get("emotion_tag", "calm"),
                context_note=payload.get("context_note", ""),
                prosody_notes=payload.get("prosody_notes", ""),
                source_id=src_id,
            )

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE extraction_draft_cards
                SET review_status = 'approved',
                    card_payload_json = ?,
                    promoted_record_id = ?,
                    reviewed_at = ?
                WHERE card_id = ?
                """,
                (json.dumps(payload, ensure_ascii=False), promoted_id, _now_iso(), card_id),
            )
        return promoted_id

    def update_approved_card(self, card_id: int, edited_payload: Dict[str, Any]) -> bool:
        """在工作台直接编辑已入正式库卡片后，同步更新 extraction_draft_cards 与对应正式表。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM extraction_draft_cards WHERE card_id = ?", (card_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Card {card_id} not found")
            cat = row["card_category"]
            pid = row["promoted_record_id"]
            p = edited_payload

            if pid:
                if cat == "self_facts":
                    conn.execute(
                        "UPDATE mem_self_facts SET title=?, event_summary=?, time_period=?, emotional_imprint=?, updated_at=? WHERE fact_id=?",
                        (p.get("title", ""), p.get("event_summary", ""), p.get("time_period", ""), p.get("emotional_imprint", ""), _now_iso(), pid),
                    )
                elif cat == "related_person_facts":
                    if p.get("is_self_participated") is True:
                        conn.execute(
                            "UPDATE mem_self_facts SET event_summary=?, updated_at=? WHERE fact_id=?",
                            (p.get("fact_summary", ""), _now_iso(), pid),
                        )
                    else:
                        conn.execute(
                            "UPDATE mem_related_person_facts SET fact_summary=?, epistemic_source=? WHERE rel_fact_id=?",
                            (p.get("fact_summary", ""), p.get("epistemic_source", ""), pid),
                        )
                elif cat == "spatiotemporal":
                    conn.execute(
                        "UPDATE mem_spatiotemporal SET era_or_year=?, event_or_environment=?, awareness_depth=?, personal_impression=? WHERE ctx_id=?",
                        (p.get("era_or_year", ""), p.get("event_or_environment", ""), p.get("awareness_depth", "daily_life_felt"), p.get("personal_impression", ""), pid),
                    )
                elif cat == "personal_knowledge":
                    conn.execute(
                        "UPDATE mem_personal_knowledge SET category=?, topic_name=?, knowledge_content=?, proficiency_now=? WHERE know_id=?",
                        (p.get("category", "life_skill"), p.get("topic_name", ""), p.get("knowledge_content", ""), p.get("proficiency_now", "roughly_remember"), pid),
                    )
                elif cat == "quirks_overrides":
                    conn.execute(
                        "UPDATE persona_quirks_overrides SET title=?, actual_quirk_detail=?, reaction_instruction=?, trigger_keywords_json=? WHERE quirk_id=?",
                        (p.get("title", ""), p.get("actual_quirk_detail", ""), p.get("reaction_instruction", ""), json.dumps(p.get("trigger_keywords") or [], ensure_ascii=False), pid),
                    )
                elif cat == "behavioral_cases":
                    conn.execute(
                        "UPDATE persona_behavioral_cases SET scenario_category=?, trigger_situation=?, first_instinct=?, actual_words_example=?, decision_and_reason=? WHERE case_id=?",
                        (p.get("scenario_category", ""), p.get("trigger_situation", ""), p.get("first_instinct", ""), p.get("actual_words_example", ""), p.get("decision_and_reason", ""), pid),
                    )
                elif cat == "utterance_examples":
                    conn.execute(
                        "UPDATE language_utterance_corpus SET utterance_text=?, emotion_tag=?, context_note=?, prosody_notes=? WHERE utt_id=?",
                        (p.get("utterance_text", ""), p.get("emotion_tag", "calm"), p.get("context_note", ""), p.get("prosody_notes", ""), pid),
                    )

            conn.execute(
                "UPDATE extraction_draft_cards SET card_payload_json=?, reviewed_at=? WHERE card_id=?",
                (json.dumps(p, ensure_ascii=False), _now_iso(), card_id),
            )
        return True

    def delete_approved_card(self, card_id: int) -> bool:
        """在工作台停用/删除一条已入正式库的卡片（软删除 is_active=0 并标记为 rejected）。"""
        table_pk = {
            "self_facts": ("mem_self_facts", "fact_id"),
            "related_person_facts": ("mem_related_person_facts", "rel_fact_id"),
            "spatiotemporal": ("mem_spatiotemporal", "ctx_id"),
            "personal_knowledge": ("mem_personal_knowledge", "know_id"),
            "quirks_overrides": ("persona_quirks_overrides", "quirk_id"),
            "behavioral_cases": ("persona_behavioral_cases", "case_id"),
            "utterance_examples": ("language_utterance_corpus", "utt_id"),
        }
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM extraction_draft_cards WHERE card_id = ?", (card_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Card {card_id} not found")
            cat = row["card_category"]
            pid = row["promoted_record_id"]
            if pid and cat in table_pk:
                tbl, pk = table_pk[cat]
                if cat == "related_person_facts":
                    try:
                        p = json.loads(row["card_payload_json"])
                        if p.get("is_self_participated") is True:
                            tbl, pk = "mem_self_facts", "fact_id"
                    except Exception:
                        pass
                conn.execute(f"UPDATE {tbl} SET is_active = 0 WHERE {pk} = ?", (pid,))
            conn.execute(
                "UPDATE extraction_draft_cards SET review_status = 'rejected', reviewed_at = ? WHERE card_id = ?",
                (_now_iso(), card_id),
            )
        return True
