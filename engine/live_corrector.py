"""
随聊实时纠偏引擎 (Live In-Chat Correction & Tuning Engine)。

让用户在与数字分身对话过程中，随时用一句自然大白话纠正：
- 记忆错误（例如：“不对，那年咱家住二楼不是三楼” / “外公没去过沈阳，删掉这条”）
- 语气与表达偏离（例如：“她不会说‘综上所述’，她会说‘反正就这么个理儿’”）
- 性格反应与执念补充（例如：“听到我不吃早饭，她第一反应是急眼数落我胃不好，不会这么客气”）
- 认知盲区补充（例如：“她不懂股票K线，遇到这个话题算她的盲区”）

纠偏落库后立即生效，并可当场重生成修正后的回复！
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .llm_client import DeepSeekClient
from .memory_store import SixDimMemoryStore
from .persona_store import PersonaLanguageStore


CORRECTION_SYSTEM_PROMPT = """你是 AI 数字分身的『实时灵魂调教与纠偏编译器』。
用户在与『人物的数字分身』对话时，对分身刚才的一句回复提出了纠偏意见。
请将用户的口语纠偏意见精准转化为底层数据库的原子修正操作（支持同时输出多个操作，没有用到的数组留空）：

1. `deactivate_self_fact_keywords`: 若分身刚才引用的某条亲历记忆是错的，给出需要停用的关键词数组（如 ["三楼", "去过沈阳"]），无则 []。
2. `new_self_facts`: 需要新增或订正写入的 (1) 本体亲历事实数组，每项含 `title`, `event_summary`, `time_period`, `emotional_imprint`。
3. `new_related_facts`: 需要新增或订正的 (2) 相关人物未亲历事实数组，每项含 `person_id`, `person_name`, `relation_to_self`, `fact_summary`, `epistemic_source`。
4. `new_ignorance_boundaries`: 若用户指出“这事她根本不懂”，新增 (6) 认知盲区数组，每项含 `domain_name`, `keywords`, `description`。
5. `new_quirks_overrides`: 若用户指出某种特殊习惯、反差脾气或针对特定话题的固定反应，新增最高优先级执念覆盖规则数组，每项含 `title`, `actual_quirk_detail`, `reaction_instruction`, `trigger_keywords`。
6. `new_behavioral_cases`: 若用户示范了“遇到这种话她应该怎么接/怎么说”，新增情境判例数组，每项含 `scenario_category`, `trigger_situation`, `actual_words_example`, `decision_and_reason`。
7. `new_forbidden_phrases`: 若分身刚才说了不像本人的书面词/AI词，列入禁用词数组（如 ["总而言之", "建议你"]）。
8. `new_utterance_examples`: 若用户提供了一句地道原话示范，加入语言原话库，每项含 `utterance_text`, `emotion_tag` (calm/warm/laugh/nagging/sigh/firm), `context_note`。
9. `summary`: 用一句话向用户汇报你刚修改了哪几个记忆或性格规则。

请严格输出单个 JSON 对象。"""


class LiveTwinCorrector:
    """将用户的随口纠偏实时编译为数据库更新并持久化。"""

    def __init__(
        self,
        mem_store: SixDimMemoryStore,
        persona_store: PersonaLanguageStore,
        llm_client: Optional[DeepSeekClient] = None,
    ) -> None:
        self.mem_store = mem_store
        self.persona_store = persona_store
        self.llm = llm_client or DeepSeekClient()

    def apply_correction(
        self,
        user_turn_text: str,
        bad_twin_reply: str,
        correction_instruction: str,
    ) -> Dict[str, Any]:
        prompt = (
            f"【对话中用户原话】：{user_turn_text}\n"
            f"【数字分身刚才不满意的回复】：{bad_twin_reply}\n"
            f"【用户的纠偏/调教指令】：{correction_instruction}"
        )
        plan = self.llm.chat_json(
            [
                {"role": "system", "content": CORRECTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
        )

        applied_counts: Dict[str, int] = {}
        src_id = self.mem_store.register_source(
            source_type="chat_correction",
            speaker="son",
            raw_transcript=correction_instruction,
            verified_status="family_verified",
            notes=f"针对回复「{bad_twin_reply[:60]}」的实时纠偏",
        )

        # 1. 停用含错误关键词的旧事实
        deact_kws = [str(k).strip() for k in (plan.get("deactivate_self_fact_keywords") or []) if str(k).strip()]
        if deact_kws:
            deact_cnt = 0
            with self.mem_store._connect() as conn:
                for kw in deact_kws:
                    cur = conn.execute(
                        "UPDATE mem_self_facts SET is_active = 0 WHERE is_active = 1 AND (title LIKE ? OR event_summary LIKE ?)",
                        (f"%{kw}%", f"%{kw}%"),
                    )
                    deact_cnt += cur.rowcount
                    cur2 = conn.execute(
                        "UPDATE mem_related_person_facts SET is_active = 0 WHERE is_active = 1 AND fact_summary LIKE ?",
                        (f"%{kw}%",),
                    )
                    deact_cnt += cur2.rowcount
            applied_counts["deactivated_old_facts"] = deact_cnt

        # 2. 新增订正后的亲历事实
        for item in plan.get("new_self_facts") or []:
            self.mem_store.add_self_fact(
                title=item.get("title", "聊天订正事实"),
                event_summary=item.get("event_summary", ""),
                time_period=item.get("time_period", ""),
                emotional_imprint=item.get("emotional_imprint", ""),
                certainty="family_supplement",
                source_id=src_id,
            )
            applied_counts["new_self_facts"] = applied_counts.get("new_self_facts", 0) + 1

        # 3. 新增订正后的相关人物事实
        for item in plan.get("new_related_facts") or []:
            pid = item.get("person_id") or "relative_corrected"
            pname = item.get("person_name") or pid
            rel = item.get("relation_to_self") or "亲属"
            self.mem_store.upsert_relation(pid, pname, rel)
            self.mem_store.add_related_person_fact(
                person_id=pid,
                fact_summary=item.get("fact_summary", ""),
                epistemic_source=item.get("epistemic_source") or "家人在对话纠偏中订正",
                certainty="family_supplement",
                source_id=src_id,
            )
            applied_counts["new_related_facts"] = applied_counts.get("new_related_facts", 0) + 1

        # 4. 新增认知盲区
        for item in plan.get("new_ignorance_boundaries") or []:
            kws = item.get("keywords") or [item.get("domain_name", "未知领域")]
            self.mem_store.add_ignorance_boundary(
                domain_name=item.get("domain_name", "聊天补充盲区"),
                keywords=kws,
                description=item.get("description", ""),
            )
            applied_counts["new_ignorance_boundaries"] = applied_counts.get("new_ignorance_boundaries", 0) + 1

        # 5. 新增高优先级执念/反应 Override（优先级设为 120 高于普通自动提取）
        for item in plan.get("new_quirks_overrides") or []:
            self.persona_store.add_quirk_override(
                title=item.get("title", "纠偏反应规则"),
                actual_quirk_detail=item.get("actual_quirk_detail", ""),
                reaction_instruction=item.get("reaction_instruction", ""),
                trigger_keywords=item.get("trigger_keywords") or [user_turn_text[:6]],
                priority=120,
                source_id=src_id,
            )
            applied_counts["new_quirks_overrides"] = applied_counts.get("new_quirks_overrides", 0) + 1

        # 6. 新增情境行为判例
        for item in plan.get("new_behavioral_cases") or []:
            self.persona_store.add_behavioral_case(
                scenario_category=item.get("scenario_category", "纠偏示范"),
                trigger_situation=item.get("trigger_situation") or user_turn_text,
                actual_words_example=item.get("actual_words_example", ""),
                decision_and_reason=item.get("decision_and_reason", ""),
                source_id=src_id,
            )
            applied_counts["new_behavioral_cases"] = applied_counts.get("new_behavioral_cases", 0) + 1

        # 7. 追加禁用词
        bad_words = [str(w).strip() for w in (plan.get("new_forbidden_phrases") or []) if str(w).strip()]
        if bad_words:
            with self.persona_store._connect() as conn:
                row = conn.execute("SELECT forbidden_ai_phrases_json FROM language_style_profile WHERE profile_id = 1").fetchone()
                cur_list = json.loads(row[0] or "[]") if row else []
                for bw in bad_words:
                    if bw not in cur_list:
                        cur_list.append(bw)
                conn.execute(
                    "UPDATE language_style_profile SET forbidden_ai_phrases_json = ? WHERE profile_id = 1",
                    (json.dumps(cur_list, ensure_ascii=False),),
                )
            applied_counts["new_forbidden_phrases"] = len(bad_words)

        # 8. 新增示范原话
        for item in plan.get("new_utterance_examples") or []:
            if item.get("utterance_text"):
                self.persona_store.add_utterance_example(
                    utterance_text=item["utterance_text"],
                    emotion_tag=item.get("emotion_tag", "calm"),
                    context_note=item.get("context_note", "聊天纠偏示范"),
                    source_id=src_id,
                )
                applied_counts["new_utterance_examples"] = applied_counts.get("new_utterance_examples", 0) + 1

        return {
            "summary": plan.get("summary", "已按纠偏意见更新记忆与人格规则"),
            "applied_counts": applied_counts,
        }
