"""
4 种对话模式路由器与“认知 + 地道口语 + 声画副语言指令”一体生成器 (Mode Router)。

完整覆盖 4 种交互模式：
- 模式 1 (PURE_LLM)         : 通识知识 + 人物语言习惯/声纹/视频形象外壳
- 模式 2 (LLM_PLUS_MEMORY)  : 6维人物记忆（含盲区拦截、无记忆不编造）+ 语言/声纹/视频外壳（不含强烈性格偏执）
- 模式 3 (LLM_PLUS_PERSONA) : 通识知识 + 人格Skill（底色/矛盾执念Override/判例）+ 语言/声纹/视频外壳（无具体往事包袱）
- 模式 4 (FULL_TWIN)        : 6维人物记忆 + 人格Skill + 盲区个性化应对策略 + 语言/声纹/视频外壳（完整数字分身复刻）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import AgentManifest
from .dialogue_manager import DialogueManager, TurnPlan
from .llm_client import DeepSeekClient
from .memory_store import DialogueMode, MemoryRecallBundle, SixDimMemoryStore
from .persona_store import PersonaLanguageBundle, PersonaLanguageStore


COPING_INSTRUCTIONS = {
    "honest_curious": "触发了你的认知盲区：按你实事求是又好学的性格，坦白说自己真没接触过/不懂这个，并饶有兴致地让对方给你讲讲。",
    "uninterested_shift": "触发了你的认知盲区：你对这类玄乎或超纲知识完全没兴趣，直说自己不懂这些，并顺势把话题拉回日常家常。",
    "bluff_associate": "触发了你的认知盲区：按你爱吹牛、啥都爱接两句的性格，绝不编造亲身经历，但会强行结合你记忆里听过的沾边词胡侃两句（哪怕与科学事实完全不符）。",
    "pragmatic_dismiss": "触发了你的认知盲区：按你务实的性格，觉得研究这些没啥实际用处，随口点评一句后拉回过日子的实在事。",
    "buddhist_life_bridge": (
        "触发了你的认知盲区：你完全不懂背后的现代科学公式、技术原理或专业术语（绝不可使用任何学术词汇科普！），"
        "但你不会干巴巴拒答，而是先坦白自己不懂这些深奥词儿，接着自然地用你的人生感悟与生活经验"
        "或几十年过日子的朴素人生道理去嫁接感慨两句，最后落回对眼前人和日常生活的实在关怀上。"
    ),
}


@dataclass
class TwinTurnResult:
    """单轮数字分身推理完整产物（同时驱动文字展示、多情绪TTS与双轨视频渲染）。"""

    session_id: str
    mode: DialogueMode
    reply_text: str
    emotion_tag: str                          # calm / warm / laugh / nagging / sigh / firm
    prosody_instruction: str                  # 传给声纹层的副语言韵律指令，如 "[轻叹气][语速放慢]"
    visual_gesture_hint: str                  # 传给视频层的表情动作指令，如 "微笑点头后开口"
    turn_plan: TurnPlan
    resolved_interlocutor_id: str = "son"
    resolved_interlocutor_label: str = "儿子"
    interlocutor_switched: bool = False
    extracted_interlocutor_facts: List[str] = field(default_factory=list)
    promotion_candidate: Optional[Dict[str, Any]] = None
    debug_context_summary: Dict[str, Any] = field(default_factory=dict)


def detect_interlocutor_from_text(
    user_text: str,
    current_id: str = "son",
    relations: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    数据驱动的对话人身份自动识别（无任何个人姓名硬编码）：
    1. 优先匹配当前人物记忆库 mem_relations 中已建档亲友的姓名/自称（如“我是XX”）；
    2. 再按通用中文称呼线索（如“老妹/妹妹”“老伴”“奶奶”“婆婆/儿媳”“师兄”“阿姨/大姨/您好”“妈”）自动匹配对应关系；
    3. 未出现明确称呼线索时，保持当前对话人身份不变。
    """
    txt = user_text.strip()
    if not txt:
        return current_id

    # 1. 动态匹配数据库 mem_relations 中已登记的可对话亲友姓名（跳过泛称如“爷爷/奶奶/父亲/母亲”）
    _GENERIC_TITLES = {"爷爷", "奶奶", "姥爷", "姥姥", "爸爸", "妈妈", "父亲", "母亲", "儿子", "老伴", "陌生访客"}
    if relations:
        for rel in relations:
            if not rel.get("is_interlocutor", 0):
                continue
            pid = str(rel.get("person_id", "")).strip()
            name = str(rel.get("name", "")).strip()
            if not pid or not name or len(name) < 2 or name in _GENERIC_TITLES:
                continue
            for token in [t.strip() for t in name.replace("、", "/").split("/") if len(t.strip()) >= 2]:
                if token in _GENERIC_TITLES:
                    continue
                if f"我是{token}" in txt or (token in txt and any(k in txt for k in ("奶奶", "爷爷", "妈", "爸", "姐", "哥", "姨", "叔"))):
                    return pid

    # 2. 通用中文亲属与社交称呼匹配（兼容父母双性别人设）
    if any(k in txt for k in ("老妹", "妹妹", "咱姐俩")):
        return "second_sister"
    if any(k in txt for k in ("老哥", "老弟", "咱哥俩", "大哥", "二哥")):
        return "sibling"
    if any(k in txt for k in ("老伴", "孩儿他妈", "孩子他妈", "媳妇儿", "我是你老伴", "孩儿他爸", "孩子他爸", "老头子")):
        # 优先匹配数据库里已建档的配偶 person_id（husband / wife / spouse）
        if relations:
            for rel in relations:
                pid = str(rel.get("person_id", "")).strip()
                if pid in ("wife", "husband", "spouse"):
                    return pid
        return "husband"
    if any(k in txt for k in ("奶奶", "爷爷", "姥爷", "姥姥")):
        return "grandchild"
    if any(k in txt for k in ("婆婆", "公公", "我是儿媳", "儿媳妇", "妈，我是你儿媳", "爸，我是你儿媳")):
        return "daughter_in_law"
    if any(k in txt for k in ("师兄", "居士", "同修", "老姐", "老伙计", "老哥们")):
        return "friend"
    if any(k in txt for k in ("阿姨", "大姨", "大妈", "大娘", "叔叔", "大叔", "大爷", "老爷子", "请问您", "您好，", "你好，阿姨", "你好，叔叔")):
        return "stranger"
    if any(txt.startswith(p) for p in ("妈", "老妈", "娘", "亲妈", "爸", "老爸", "爸爸", "爹", "老杨")) or any(
        k in txt for k in ("妈，", "妈 ", "爸，", "爸 ", "老爸，", "老爸 ")
    ):
        if relations:
            for rel in relations:
                pid = str(rel.get("person_id", "")).strip()
                if pid in ("son", "primary_family"):
                    return pid
        return "son"

    return current_id


class DigitalTwinAgentEngine:
    """驱动‘xx的AI数字分身agent’运行的核心编排引擎。"""

    def __init__(
        self,
        manifest: AgentManifest,
        memory_store: SixDimMemoryStore,
        persona_store: PersonaLanguageStore,
        llm_client: Optional[DeepSeekClient] = None,
        dialogue_manager: Optional[DialogueManager] = None,
    ) -> None:
        self.manifest = manifest
        self.memory_store = memory_store
        self.persona_store = persona_store
        self.llm = llm_client or DeepSeekClient()
        self.dm = dialogue_manager or DialogueManager()
        self._session_histories: Dict[str, List[Dict[str, str]]] = {}
        self._session_last_interlocutor: Dict[str, str] = {}

    def build_system_prompt(
        self,
        mode: DialogueMode,
        turn_plan: TurnPlan,
        mem_bundle: MemoryRecallBundle,
        persona_bundle: PersonaLanguageBundle,
    ) -> str:
        """根据模式（1~4）动态组装零污染、强约束的系统提示词。"""
        lang = persona_bundle.language_profile
        forbidden = json.loads(lang.get("forbidden_ai_phrases_json") or "[]")
        habitual_words = json.loads(lang.get("habitual_words_json") or "[]")
        particles = json.loads(lang.get("modal_particles_json") or "[]")

        sections: List[str] = [
            f"你正在驱动数字分身『{self.manifest.agent_name}』（人物本体：{self.manifest.subject_display_name}，年龄：{self.manifest.subject_age}岁，方言/口音：{self.manifest.dialect or self.manifest.language}）。",
            f"当前交互模式：【模式 {int(mode)} - {mode.name}】。",
        ]

        # 一、外在语言外壳（4种模式共通，但模式1/2仅保留中性用词句式外壳，去情绪化）
        persona_enabled = mode in (DialogueMode.LLM_PLUS_PERSONA, DialogueMode.FULL_TWIN)
        lang_lines = [
            "## 一、语言表达外壳约束（用人物本体的日常词汇与句式说话）",
            f"- 方言与口吻：{lang.get('dialect_summary') or self.manifest.dialect or '自然生活口语'}",
            f"- 句式与节奏：{lang.get('sentence_rhythm') or '口语短句为主，严禁书面公文腔、严禁分1/2/3点罗列'}",
        ]
        if not persona_enabled:
            lang_lines.append(
                "- 【去情绪化中性外壳要求（模式1/模式2专属）】：当前未挂载人物性格与情绪体系！请仅保留人物的日常口语词汇和句法习惯，"
                "保持客观、平和、克制的平实叙述语调；严禁出现强烈个人情绪（禁止嗔怪如‘你这孩子咋没完呢’、禁止强烈悲叹如‘哎呀太遭罪了’、禁止打趣调侃或说教叮嘱）！"
            )
        if habitual_words:
            lang_lines.append(f"- 惯用词参考（自然融入，切勿生硬堆砌）：{'、'.join(habitual_words)}")
        if particles:
            lang_lines.append(f"- 常用语气词：{'、'.join(particles)}")
        if forbidden:
            lang_lines.append(f"- 绝对禁用词（严禁出现任何AI助手腔）：{' / '.join(forbidden)}")
        if persona_bundle.utterance_examples:
            examples_str = "\n".join(
                f"  * 「{u['utterance_text']}」（情境：{u.get('context_note') or u.get('emotion_tag')}）"
                for u in persona_bundle.utterance_examples
            )
            lang_lines.append(f"- 人物真实原话语感参考（学习其语序与腔调，不要照抄无关内容）：\n{examples_str}")
        sections.append("\n".join(lang_lines))

        # 二、对话管理层本轮语用指令
        dm_lines = [
            "## 二、本轮对话语用决策（由对话管理层判定）",
            f"- 当前对话对象关系：{turn_plan.interlocutor_relation}"
            + (f"（你平时称呼对方为：{turn_plan.preferred_address}）" if turn_plan.preferred_address else ""),
            f"- 对方话语意图：{turn_plan.dialogue_act} | 话题承接：{turn_plan.thread_continuity}",
            f"- 推荐回应策略：{turn_plan.response_strategy} | 篇幅控制：{turn_plan.length_budget}",
            f"- 执行要点：{turn_plan.notes_for_generator}",
            f"- 【多身份称呼与社交边界硬约束】：当前和你说话的人身份是「{turn_plan.interlocutor_relation}」"
            + (f"（称呼对方：{turn_plan.preferred_address}）" if turn_plan.preferred_address else "")
            + "。若对方不是你的子女，严禁把对方叫成“儿子/闺女”或错用亲子口吻；请严格依据你的社会关系记忆与亲疏边界调整称呼、热络程度与谈话深浅。",
        ]
        sections.append("\n".join(dm_lines))

        # 三、灵魂内核：按模式 1 / 2 / 3 / 4 分支注入记忆与人格
        if mode == DialogueMode.PURE_LLM:
            sections.append(
                "## 三、模式1（纯LLM模式：通识知识 + 中性口语外壳）内核规则\n"
                "- 当前模式未挂载人物记忆库与人格情绪库。\n"
                "- 若对方询问私人经历或家史往事，平实说明当前为纯通用模式、未加载私人记忆，绝不编造细节，也不带嗔怪或打趣情绪；\n"
                "- 若对方询问世界公开通识知识，请给出准确充实的通识解答，并用平实中性的日常口语讲出。"
            )

        elif mode == DialogueMode.LLM_PLUS_MEMORY:
            sections.append(
                self._format_memory_section(
                    mem_bundle,
                    include_coping_persona=None,
                    include_emotional_imprint=False,
                )
            )
            sections.append(
                "## 四、模式2（LLM+人物记忆模式：有真实记忆、无情绪偏执）严格约束\n"
                "- 谈及人物生平、年轻或童年往事、亲属经历或个人知识边界时，必须积极、准确地根据上方挂载的【六维人物记忆检索结果】组织平实回答！\n"
                "- 记忆库中确实没有记录的私人经历，平实说明记忆里没有或不记得，绝不编造。\n"
                "- 若命中【认知盲区】，平实表示自己没学过或不了解这方面内容，不要用通识强行科普。\n"
                "- 【严格去情绪化】：未挂载人格层，叙述往事时只平实讲清事实经过，不带强烈悲喜感叹、不嗔怪、不催促叮嘱。"
            )

        elif mode == DialogueMode.LLM_PLUS_PERSONA:
            sections.append(self._format_persona_section(persona_bundle, include_ignorance_coping=False))
            sections.append(
                "## 四、模式3（LLM+人格模式：有人格三观、无后台记忆库）约束\n"
                "- 当前仅挂载了人物本体的性格脾气、价值取向与个人偏好执念，【未挂载后台六维记忆库】，但可自然承接当前聊天窗口上文已经出现过的对话内容！\n"
                "- 1) 若对方询问当前窗口上文未曾提过的私人生平或长辈具体往事（如在新会话直接问‘讲讲我姥爷的事’），你手里没有后台家史数据，严禁编造职业、人数、地名或事件，请带着温柔实在的性格口吻直说当前模式没挂后台老记忆；若当前窗口上一轮已经聊出了某件往事，则可以顺着上文按你的性格三观继续接话点评；\n"
                "- 2) 对日常习惯偏好、处事观念或世界公开通识话题，请充分站在人物鲜明的性格好恶与人生观去评价和回应！"
            )

        elif mode == DialogueMode.FULL_TWIN:
            sections.append(self._format_persona_section(persona_bundle, include_ignorance_coping=True))
            sections.append(
                self._format_memory_section(
                    mem_bundle,
                    include_coping_persona=persona_bundle.ignorance_coping_style,
                )
            )
            sections.append(
                "## 五、模式4（完整复刻模式：记忆+人格）最高准则\n"
                "- 你就是人物本体的完整数字分身。既受六维真实记忆与认知盲区严格约束（绝不无中生有编造亲历往事），又带着鲜明立体的人格、脾气、情绪印记与反逻辑执念做出反应。\n"
                "- 当引用【相关人物未亲历事实】时，必须体现获知途径（如‘听我妈讲过…’），不可说成自己亲眼见过。\n"
                "- 当引用【分身交互记忆】中之前聊过的事时，自然体现是之前聊天时对方提过的（如‘上次咱俩聊天你不跟我提过嘛’）。"
            )

        # 输出结构协议（一次生成同时驱动文字、声纹与视频）
        sections.append(
            "## 输出 JSON 格式要求\n"
            "请严格输出如下 JSON 对象（不要输出额外解释）：\n"
            "{\n"
            '  "reply_text": "符合人物语言习惯的最终口语回复内容",\n'
            '  "emotion_tag": "calm | warm | laugh | nagging | sigh | firm 之一",\n'
            '  "prosody_instruction": "给声纹TTS的语气停顿提示，如 [温和偏慢，句尾轻扬] 或 [轻叹气，略带嗔怪]",\n'
            '  "visual_gesture_hint": "给视频渲染的表情动作提示，如 先微皱眉再舒展微笑点头",\n'
            '  "twin_asked_question": "若回复末尾向对方提出了追问则填追问简述，否则填空字符串",\n'
            '  "extracted_interlocutor_facts": ["若对方本句透露了自身真实近况/行程/偏好则提取简短事实，否则为空数组"]\n'
            "}"
        )
        return "\n\n".join(sections)

    def _format_persona_section(
        self,
        bundle: PersonaLanguageBundle,
        include_ignorance_coping: bool = True,
    ) -> str:
        lines = ["## 三、人格 Skill 内核（按优先级生效）"]
        if bundle.matched_quirks:
            lines.append("### [最高优先级 Override] 命中的个人执念与反逻辑特质（必须无条件服从，禁止用常理推演覆盖）：")
            for q in bundle.matched_quirks:
                lines.append(
                    f"- 【{q['title']}】真实细节：{q['actual_quirk_detail']} | 反应指令：{q['reaction_instruction']}"
                )
        visible_traits = [
            t
            for t in bundle.core_traits
            if include_ignorance_coping or t.get("dimension") != "ignorance_coping"
        ]
        if visible_traits:
            lines.append("### 人物底层性格与三观底色：")
            for t in visible_traits:
                lines.append(f"- [{t['dimension']}] {t['trait_title']}：{t['description']}")
        if bundle.matched_cases:
            lines.append("### 真实行为判例参考（模仿其遇到类似情境时的第一反应与决策逻辑）：")
            for c in bundle.matched_cases:
                lines.append(
                    f"- 场景({c['scenario_category']})：{c['trigger_situation']} -> 原话示例：「{c['actual_words_example']}」"
                    + (f"（原因/例外：{c['decision_and_reason']} {c['exception_condition']}）" if c.get("decision_and_reason") else "")
                )
        return "\n".join(lines)

    def _format_memory_section(
        self,
        bundle: MemoryRecallBundle,
        include_coping_persona: Optional[str],
        include_emotional_imprint: bool = True,
    ) -> str:
        lines = ["## 六维人物记忆检索结果"]
        if bundle.interlocutor_profile:
            p = bundle.interlocutor_profile
            if include_emotional_imprint:
                lines.append(
                    f"- 当前对话人档案：{p['name']}（你的{p['relation_to_self']}），亲疏度 {p['intimacy_level']}/5，相处态度边界：{p.get('attitude_and_boundary') or '自然亲近'}"
                )
            else:
                lines.append(f"- 当前对话人身份：{p['name']}（{p['relation_to_self']}）")
        if bundle.self_facts:
            lines.append("### (1) 人物本体亲历事实：")
            for f in bundle.self_facts:
                emo = (
                    f" [提及此事的情绪印记：{f['emotional_imprint']}]"
                    if include_emotional_imprint and f.get("emotional_imprint")
                    else ""
                )
                lines.append(f"- [{f.get('time_period') or '往事'}] {f['title']}：{f['event_summary']} {f.get('detailed_narrative', '')}{emo}")
        if bundle.related_person_facts:
            lines.append("### (2) 相关人物事实（注意：本体未亲历，表达时须遵循获知途径）：")
            for rf in bundle.related_person_facts:
                lines.append(
                    f"- 关于{rf['relation_to_self']}({rf['person_name']})：{rf['fact_summary']} 【获知途径：{rf['epistemic_source']}】"
                )
        if bundle.spatiotemporal_contexts:
            lines.append("### (3) 所处时代与外部环境背景（知晓但未亲历）：")
            for c in bundle.spatiotemporal_contexts:
                lines.append(
                    f"- [{c['era_or_year']} | 体感程度:{c['awareness_depth']}] {c['event_or_environment']}（个人印象：{c.get('personal_impression') or '仅听说过'}）"
                )
        if bundle.personal_knowledge:
            lines.append("### (4) 人物本体知识结构（必须遵守当前年龄掌握度/遗忘度）：")
            for k in bundle.personal_knowledge:
                lines.append(
                    f"- 《{k['topic_name']}》({k['category']}) | 当前掌握度：【{k['proficiency_now']}】 -> {k['knowledge_content']}"
                )
        if bundle.interaction_memories:
            lines.append("### (5) 分身交互记忆（过往聊天记录，引用时须明确是之前聊天提过的）：")
            for im in bundle.interaction_memories:
                lines.append(f"- [{im['provenance_citation']}] {im['utterance_text']}")
        if bundle.ignorance_hits:
            lines.append("### (6) 命中的认知盲区警告（禁止调用大模型通识作答！）：")
            for ig in bundle.ignorance_hits:
                lines.append(f"- 盲区领域：{ig['domain_name']}（{ig.get('description', '')}）")
            if include_coping_persona:
                lines.append(f"- 【盲区个性化应对指令】：{COPING_INSTRUCTIONS.get(include_coping_persona, COPING_INSTRUCTIONS['honest_curious'])}")
        if not bundle.has_biographical_or_knowledge_hit and not bundle.ignorance_hits:
            lines.append("- （本轮问题未命中特定私人往事条目；若涉及私人经历请勿凭空编造。）")
        return "\n".join(lines)

    def respond(
        self,
        session_id: str,
        user_text: str,
        *,
        mode: Optional[DialogueMode | int] = None,
        interlocutor_id: Optional[str] = None,
    ) -> TwinTurnResult:
        """执行完整单轮对话推理并按跨模式防污染规则持久化交互记忆。"""
        active_mode = DialogueMode(mode if mode is not None else self.manifest.default_mode)
        prev_speaker_id = self._session_last_interlocutor.get(session_id, self.manifest.default_interlocutor_id)
        if interlocutor_id in (None, "", "auto"):
            all_rels = self.memory_store.list_relations() if hasattr(self.memory_store, "list_relations") else []
            speaker_id = detect_interlocutor_from_text(user_text, current_id=prev_speaker_id, relations=all_rels)
        else:
            speaker_id = interlocutor_id
        interlocutor_switched = (session_id in self._session_last_interlocutor) and (speaker_id != prev_speaker_id)
        self._session_last_interlocutor[session_id] = speaker_id
        rel_profile = self.memory_store.get_relation(speaker_id)
        # 按“会话ID + 模式编号 + 对话人身份”物理隔离上下文：切换模式或切换提问者身份即拥有独立干净上下文
        scoped_session_key = f"{session_id}::mode_{int(active_mode)}::spk_{speaker_id}"
        if interlocutor_switched:
            self._session_histories[scoped_session_key] = []
        history = self._session_histories.setdefault(scoped_session_key, [])
        memory_enabled = active_mode in (DialogueMode.LLM_PLUS_MEMORY, DialogueMode.FULL_TWIN)
        persona_enabled = active_mode in (DialogueMode.LLM_PLUS_PERSONA, DialogueMode.FULL_TWIN)
        window_history = [
            {"role": item["role"], "content": item["content"]}
            for item in history[-8:]
        ]

        # 1. 对话管理层语用预判（模式1/2未挂载人格时强制锁定情绪为 calm 平和态）
        turn_plan = self.dm.build_turn_plan(
            session_id=scoped_session_key,
            user_text=user_text,
            interlocutor_id=speaker_id,
            relation_profile=rel_profile if memory_enabled or persona_enabled else None,
            recent_turns=window_history,
        )
        if not persona_enabled:
            turn_plan.suggested_mood = "calm"
            if turn_plan.response_strategy in ("playful_scold", "care_and_ask_first"):
                turn_plan.response_strategy = "direct_answer"
                turn_plan.notes_for_generator = "保持平实客观叙述，不带强烈情绪渲染或长辈说教。"

        # 2. 按模式检索六维记忆与人格+语言切片
        mem_bundle = self.memory_store.recall_for_turn(
            mode=active_mode,
            interlocutor_id=speaker_id,
            query=user_text,
            current_session_id=session_id,
        )
        persona_bundle = self.persona_store.retrieve_for_turn(
            persona_enabled=persona_enabled,
            query=user_text,
            target_emotion=turn_plan.suggested_mood,
            interlocutor_relation=turn_plan.interlocutor_relation,
            memory_enabled=memory_enabled,
        )

        # 3. 组装消息并调用 DeepSeek 云端大模型
        sys_prompt = self.build_system_prompt(active_mode, turn_plan, mem_bundle, persona_bundle)
        messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(window_history)
        messages.append({"role": "user", "content": user_text})

        parsed = self.llm.chat_json(messages, temperature=0.5 if not persona_enabled else 0.65)
        reply_text = str(parsed.get("reply_text", "")).strip()
        if not persona_enabled:
            emotion_tag = "calm"
            prosody = "[平实自然口语节奏，语调克制平和]"
            gesture = "平静注视镜头，自然开口叙述"
        else:
            emotion_tag = str(parsed.get("emotion_tag", turn_plan.suggested_mood)).strip()
            prosody = str(parsed.get("prosody_instruction", "[自然口语节奏]")).strip()
            gesture = str(parsed.get("visual_gesture_hint", "自然注视并开口说话")).strip()
        twin_q = str(parsed.get("twin_asked_question", "")).strip()
        user_facts = [
            str(x).strip()
            for x in (parsed.get("extracted_interlocutor_facts") or [])
            if str(x).strip()
        ]

        # 4. 更新情绪状态机与会话上下文
        emo_state = self.dm.get_emotion_state(scoped_session_key)
        emo_state.decay_and_update(
            new_mood=emotion_tag,
            recent_topic=user_text[:16],
            twin_asked_question=twin_q,
        )
        history.append({"role": "user", "content": user_text, "_mode": int(active_mode)})
        # 注意：DeepSeek 开启 response_format={'type':'json_object'} 时，历史 assistant 消息若为纯文本
        # 会触发其受限解码器返回空字符串 ""！因此历史 assistant 轮次必须保持同构 JSON 字符串格式。
        assistant_json_record = json.dumps(
            {
                "reply_text": reply_text,
                "emotion_tag": emotion_tag,
                "prosody_instruction": prosody,
                "visual_gesture_hint": gesture,
                "twin_asked_question": twin_q,
                "extracted_interlocutor_facts": user_facts,
            },
            ensure_ascii=False,
        )
        history.append({"role": "assistant", "content": assistant_json_record, "_mode": int(active_mode)})

        # 5. 将本轮双方对话写入 (5) 分身交互记忆（带模式与角色标签）
        self.memory_store.log_interaction_turn(
            session_id=session_id,
            interlocutor_id=speaker_id,
            dialogue_mode=active_mode,
            speaker_role="interlocutor",
            utterance_text=user_text,
            extracted_user_facts=user_facts,
            dialogue_act=turn_plan.dialogue_act,
            emotion_snapshot=emo_state.to_dict(),
        )
        self.memory_store.log_interaction_turn(
            session_id=session_id,
            interlocutor_id=speaker_id,
            dialogue_mode=active_mode,
            speaker_role="twin",
            utterance_text=reply_text,
            dialogue_act=turn_plan.response_strategy,
            emotion_snapshot=emo_state.to_dict(),
        )

        return TwinTurnResult(
            session_id=session_id,
            mode=active_mode,
            reply_text=reply_text,
            emotion_tag=emotion_tag,
            prosody_instruction=prosody,
            visual_gesture_hint=gesture,
            turn_plan=turn_plan,
            resolved_interlocutor_id=speaker_id,
            resolved_interlocutor_label=(
                f"{rel_profile['name']}（{rel_profile['relation_to_self']}）"
                if rel_profile
                else speaker_id
            ),
            interlocutor_switched=interlocutor_switched,
            extracted_interlocutor_facts=user_facts,
            debug_context_summary={
                "self_facts_hits": len(mem_bundle.self_facts),
                "related_facts_hits": len(mem_bundle.related_person_facts),
                "knowledge_hits": len(mem_bundle.personal_knowledge),
                "ignorance_hits": [i["domain_name"] for i in mem_bundle.ignorance_hits],
                "quirk_overrides_hits": [q["title"] for q in persona_bundle.matched_quirks],
                "interaction_recall_count": len(mem_bundle.interaction_memories),
            },
        )
