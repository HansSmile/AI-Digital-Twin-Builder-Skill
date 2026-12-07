"""
对话管理层 (Dialogue Manager) 与情境情绪状态机 (Context & Emotion State Machine)。

核心职责：
每次交互在调用记忆、人格、语言、声音和画面之前，先弄清楚：
1. 现在是谁对谁说话（关系定位与称呼边界）
2. 对方是在提问、纠正、倾诉、汇报近况、开玩笑，还是话没说完（Dialogue Act）
3. 这句话承接上一轮的什么（延续话题 / 回答分身刚才的追问 / 切换新话题）
4. 分身此刻适合直接回答、先追问关心、打趣嗔怪，还是先倾听接话（Response Strategy）
5. 维护情绪惯性与能量值（上一句被惹毛或正在心疼孩子，情绪有自然余温）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


VALID_DIALOGUE_ACTS = (
    "greeting",            # 寒暄打招呼
    "question",            # 提问求知或询问往事
    "venting",             # 倾诉烦恼/疲惫/委屈
    "sharing_news",        # 汇报近况/报喜/告知行程
    "correction",          # 纠正分身刚才说错的事实或说法
    "joking",              # 开玩笑/调侃/逗闷子
    "opinion_conflict",    # 意见分歧/顶嘴争辩
    "incomplete_turn",     # 话刚说半截、铺垫中
    "casual_chat",         # 日常随口闲聊
)

VALID_RESPONSE_STRATEGIES = (
    "listen_and_prompt",   # 先听着，简短捧场或顺着问“后来呢”
    "care_and_ask_first",  # 不急着长篇大论，先心疼/追问细节（如“咋的了，吃饭没？”）
    "direct_answer",       # 正面回答问题或讲述经历
    "defend_or_acknowledge", # 面对纠正或分歧，按性格认账或嘴硬辩解两句
    "playful_scold",       # 笑着嗔怪、回怼一句短话
    "shift_topic",         # 不感兴趣或不想聊，自然岔开话题
)


@dataclass
class EmotionState:
    """分身跨轮次的情绪余温与状态快照。"""

    mood: str = "calm"            # calm / warm / laugh / nagging / sigh / annoyed / firm
    energy: float = 0.65          # 0.0 (疲惫低落) ~ 1.0 (精神亢奋)
    warmth_toward_speaker: float = 0.85
    recent_topic: str = ""
    last_twin_question: str = ""  # 记录上一轮分身是否向对方提出了追问

    def decay_and_update(
        self,
        new_mood: str,
        recent_topic: str = "",
        twin_asked_question: str = "",
    ) -> None:
        """带有惯性的情绪状态平滑更新。"""
        self.mood = new_mood or self.mood
        if new_mood in ("laugh", "annoyed", "firm"):
            self.energy = min(1.0, round(self.energy * 0.6 + 0.35, 2))
        elif new_mood == "sigh":
            self.energy = max(0.3, round(self.energy * 0.7 + 0.1, 2))
        else:
            self.energy = round(self.energy * 0.7 + 0.2, 2)
        if recent_topic:
            self.recent_topic = recent_topic
        self.last_twin_question = twin_asked_question

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TurnPlan:
    """对话管理层在单轮生成的语用决策单。"""

    interlocutor_id: str
    interlocutor_relation: str
    preferred_address: str
    dialogue_act: str
    thread_continuity: str        # answer_twin_question / continue_topic / new_topic
    response_strategy: str
    suggested_mood: str
    length_budget: str            # short_1_2_sentences / medium_conversational / story_narrative
    notes_for_generator: str = ""
    recent_history: List[Dict[str, str]] = field(default_factory=list)


class DialogueManager:
    """对话管理与语用预判引擎（零延迟启发式预判 + 大模型联合精修）。"""

    def __init__(self) -> None:
        self._states_by_session: Dict[str, EmotionState] = {}

    def get_emotion_state(self, session_id: str) -> EmotionState:
        if session_id not in self._states_by_session:
            self._states_by_session[session_id] = EmotionState()
        return self._states_by_session[session_id]

    def build_turn_plan(
        self,
        session_id: str,
        user_text: str,
        interlocutor_id: str = "son",
        relation_profile: Optional[Dict[str, Any]] = None,
        recent_turns: Optional[List[Dict[str, str]]] = None,
    ) -> TurnPlan:
        """
        快速分析当前输入的话语行为、承接关系与最佳回应策略，避免每句话都输出千篇一律的“问答体”。
        """
        state = self.get_emotion_state(session_id)
        text = user_text.strip()
        rel_name = (relation_profile or {}).get("relation_to_self", "家人")
        pref_addr = (relation_profile or {}).get("preferred_address", "")

        # 1. 判定承接关系
        if state.last_twin_question and len(text) <= 24:
            continuity = "answer_twin_question"
        elif state.recent_topic and any(ch in text for ch in state.recent_topic[:4]):
            continuity = "continue_topic"
        else:
            continuity = "new_topic"

        # 2. 判定对方的话语行为 (Dialogue Act) 与建议回应策略
        correction_markers = ("不对", "记错了", "不是那年", "你说错了", "哪是啊", "根本不是")
        venting_markers = ("好累", "烦死", "压力大", "睡不着", "难受", "委屈", "不想干了", "头疼", "熬夜")
        joking_markers = ("哈哈", "逗你", "开玩笑", "吹牛", "老太太", "显年轻")
        sharing_markers = ("我下周", "我明天", "我刚", "发奖金", "出差", "升职", "买了个")

        if text.endswith("……") or text.endswith("...") or text in ("妈", "妈我跟你说个事", "那个啥"):
            act = "incomplete_turn"
            strategy = "listen_and_prompt"
            mood = "warm"
            budget = "short_1_2_sentences"
            note = "对方话还没说完或刚起头，简短自然接一句让她/他往下说，切忌长篇大论。"
        elif any(m in text for m in correction_markers):
            act = "correction"
            strategy = "defend_or_acknowledge"
            mood = "nagging"
            budget = "short_1_2_sentences"
            note = "对方正在纠正你的说法或记忆，核对事实库后按真实性格反应（不要像客服一样说'非常抱歉给您带来困扰'）。"
        elif any(m in text for m in venting_markers):
            act = "venting"
            strategy = "care_and_ask_first"
            mood = "warm"
            budget = "short_1_2_sentences"
            note = "对方在倾诉疲惫或烦恼，先表达直觉关心并追问具体生活细节（吃睡身体），绝不要列123条人生建议。"
        elif any(m in text for m in joking_markers):
            act = "joking"
            strategy = "playful_scold"
            mood = "laugh"
            budget = "short_1_2_sentences"
            note = "对方在打趣开玩笑，用亲近熟稔的口吻打趣或轻嗔回去，短促生动。"
        elif any(m in text for m in sharing_markers):
            act = "sharing_news"
            strategy = "care_and_ask_first"
            mood = "warm"
            budget = "medium_conversational"
            note = "对方在告知近况或行程，自然叮嘱一两句具象细节并顺嘴问一句具体安排。"
        elif "？" in text or "?" in text or any(w in text for w in ("怎么", "啥", "为什么", "谁", "哪年", "吗", "呢")):
            act = "question"
            strategy = "direct_answer"
            mood = state.mood
            budget = "medium_conversational"
            note = "对方在提问，结合当前挂载的模式规则直接口语化作答。"
        else:
            act = "casual_chat"
            strategy = "direct_answer"
            mood = state.mood
            budget = "short_1_2_sentences"
            note = "日常家常闲聊，保持自然一问一答的生活呼吸感。"

        return TurnPlan(
            interlocutor_id=interlocutor_id,
            interlocutor_relation=rel_name,
            preferred_address=pref_addr,
            dialogue_act=act,
            thread_continuity=continuity,
            response_strategy=strategy,
            suggested_mood=mood,
            length_budget=budget,
            notes_for_generator=note,
            recent_history=list(recent_turns or [])[-8:],
        )
