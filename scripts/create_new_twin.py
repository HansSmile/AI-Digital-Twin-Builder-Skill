"""
通用 AI 数字分身一键脚手架脚本 (create_new_twin.py)。

用法示例：
  python scripts/create_new_twin.py --name "父亲" --age 62 --dialect "东北普通话" --interlocutor "儿子"

自动创建：
  1. agents/<name>的AI数字分身agent/ 标准目录结构（data / media / outputs / era_snapshots）
  2. agent_manifest.json 配置文件
  3. 初始化六维记忆 SQLite 数据库 + 三层人格表 + 首个年代时间轴快照 + 亲友关系基线
  4. 专属《首次素材采集与访谈提纲.md》引导文档
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SKILL_DIR.parent
sys.path.insert(0, str(SKILL_DIR))

from engine.config import AgentManifest  # noqa: E402
from engine.era_timeline import EraTimelineManager  # noqa: E402
from engine.memory_store import SixDimMemoryStore  # noqa: E402
from engine.persona_store import PersonaLanguageStore  # noqa: E402


INTERVIEW_GUIDE_TEMPLATE = """# {agent_name} · 首次素材采集与灵魂访谈提纲

> 创建日期：{today} | 目标人物：{name}（基准年龄 {age} 岁，口音：{dialect}）

## 一、 声音与视频素材采集清单（黄金标准）
1. **高清视频/干声（用于声纹复刻与视频底板）**：
   - 建议在安静室内用手机/相机拍摄 **15~30 分钟面对面自然唠嗑视频**（24kHz+ 采样率，尽量避免多人同时插话）；
   - 另拍 **10~15 秒自然坐姿、轻微呼吸眨眼、不说话的正面半身录像**，作为轨 A 无缝倾听底板；
   - 截取 **1 段 5~10 秒正面自然说话高清视频切片**（放入 `media/video_refs/` 并命名为 `*ref_video*.mp4`），并留存 **1~3 张正面清晰人像照片**作兜底，作为云端 `Wan 3.0`（默认 720P，优先视频切片基准）精品视频参考素材。
2. **日常通话/语音/图文（仅用于提取记忆与性格，严禁混入声纹训练）**：
   - 可原地引用微信语音、通话录音、老日记、家庭相册等素材，系统会自动按说话人分离并提炼六维记忆卡片。

## 二、 必问的 10 个“灵魂与反逻辑执念”访谈问题
1. **反逻辑双标/小怪癖**：有没有什么事在别人看来“说不通”，但 TA 一直坚持？（例：极度爱干净但某件随身物品从不擦、嘴上说别乱花钱但给晚辈买东西从不手软）
2. **人生最难忘的苦与甜**：年轻时最艰难的一段经历是什么？人生转折点或最知足快乐的时刻是什么？
3. **家庭社会关系图谱**：家里有哪些核心亲友（配偶、子女、兄弟姐妹、孙辈等）？TA 分别怎么称呼他们、对不同人说话分寸有何不同？
4. **报喜时的第一反应**：当你告诉 TA 一个好消息时，TA 第一句话通常会怎么接？
5. **诉苦/熬夜加班时的第一反应**：当你喊累或生病时，TA 是先心疼安慰，还是先急眼数落？
6. **被晚辈纠正/意见分歧时**：TA 会虚心接受、嘴硬半天再偷偷改，还是坚持己见？
7. **高频口头禅与方言词**：TA 平时最常挂在嘴边的 5~10 个口语词/语气词是什么？绝对不会说哪些书面语？
8. **认知盲区与应对方式**：TA 不懂哪些现代科技/金融/网络新词？遇到听不懂的话题时，会坦诚说不懂、笑呵呵岔开，还是用自己的人生经验/信仰去类比解释？
9. **日常作息与生活技能**：每天在家固定做什么？最拿手的生活本领或拿手菜是什么？
10. **历史年代老素材（跨 50 年时间轴）**：手里有没有 TA 10 年前、20 年前甚至更早的老照片/老录音？可以单独建一个历史年代快照！
"""


def create_new_twin(
    *,
    name: str,
    age: int,
    dialect: str,
    interlocutor: str,
    agents_root: Path | None = None,
) -> Path:
    root = agents_root or (WORKSPACE_ROOT / "agents")
    agent_name = f"{name}的AI数字分身agent"
    agent_dir = root / agent_name

    for sub in (
        "data",
        "media/voice_refs",
        "media/video_refs",
        "media/era_snapshots",
        "outputs/tts_audio",
        "outputs/hq_video",
        "outputs/realtime_video",
    ):
        (agent_dir / sub).mkdir(parents=True, exist_ok=True)

    today = datetime.date.today().isoformat()
    safe_id = f"twin_{abs(hash(name)) % 100000}"
    manifest = AgentManifest(
        agent_id=safe_id,
        agent_name=agent_name,
        subject_display_name=name,
        subject_age=age,
        dialect=dialect,
        default_mode=4,
        default_interlocutor_id="primary_family",
    )
    manifest_path = agent_dir / "agent_manifest.json"
    manifest.save(manifest_path)

    db_path = agent_dir / "data" / "twin.sqlite3"
    ms = SixDimMemoryStore(db_path)
    ps = PersonaLanguageStore(db_path)
    ms.upsert_relation(
        "primary_family",
        interlocutor,
        interlocutor,
        preferred_address=interlocutor,
        reverse_address=name,
        intimacy_level=5,
        attitude_and_boundary="至亲家人，说话自然亲切实在，不客套不打官腔。",
        is_interlocutor=True,
    )
    ms.upsert_relation(
        "stranger",
        "陌生访客",
        "初次见面的陌生人",
        preferred_address="您",
        reverse_address="您好",
        intimacy_level=1,
        attitude_and_boundary="礼貌客气有分寸，不套近乎、不透露家庭隐私。",
        is_interlocutor=True,
    )
    ps.add_core_trait(
        dimension="baseline_temperament",
        trait_title=f"{age}岁基础性格底色",
        description=f"{age}岁、说{dialect}、真诚朴实；遇到超出自身生活经验或时代认知的话题，坦诚表示不太懂，不强行装懂编造。",
        applicable_age=age,
        coping_code="honest_curious",
    )

    # 初始化首版年代时间轴快照
    em = EraTimelineManager(db_path=db_path, agent_dir=agent_dir)
    if not em.list_eras():
        em.create_era_snapshot(
            era_label=f"{today[:7].replace('-', '年')}月 · {age}岁（初始建档）",
            recorded_date=today,
            subject_age=age,
            notes="初始建档快照，待录入首版声音复刻 voice_id 与高清形象参考照。",
            activate=True,
        )

    guide_path = agent_dir / "首次素材采集访谈提纲.md"
    guide_path.write_text(
        INTERVIEW_GUIDE_TEMPLATE.format(
            agent_name=agent_name, today=today, name=name, age=age, dialect=dialect
        ),
        encoding="utf-8",
    )
    return agent_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="一键初始化新的 AI 数字分身 Agent 实例目录与数据库")
    parser.add_argument("--name", required=True, help="人物称呼（如：父亲、爷爷、外婆）")
    parser.add_argument("--age", type=int, default=60, help="人物当前基准年龄")
    parser.add_argument("--dialect", default="普通话", help="方言/口音特征（如：东北话、四川话）")
    parser.add_argument("--interlocutor", default="儿子", help="主要对话人身份（如：儿子、女儿、孙子）")
    parser.add_argument("--agents-root", default="", help="可选：自定义输出根目录（默认 workspace/agents）")
    args = parser.parse_args()

    out_root = Path(args.agents_root) if args.agents_root else None
    agent_dir = create_new_twin(
        name=args.name,
        age=args.age,
        dialect=args.dialect,
        interlocutor=args.interlocutor,
        agents_root=out_root,
    )
    print(f"[OK] 已创建新数字分身实例: {agent_dir}")
    print(f"  - 配置文件: {agent_dir / 'agent_manifest.json'}")
    print(f"  - 六维记忆库: {agent_dir / 'data' / 'twin.sqlite3'}")
    print(f"  - 访谈提纲: {agent_dir / '首次素材采集访谈提纲.md'}")


if __name__ == "__main__":
    main()
