# AI数字分身制作skill (AI Digital Twin Builder Skill)

一套通用、可复用、跨平台的 **AI 数字分身采集、建模、训练与 Agent 制作全流程技能包与本地工作台**。  
适用于 **Antigravity、Codex、Claude Code 及豆包（Doubao）** 等 AI 助手，用于引导创作者从原始视频、音频、通话记录与照片出发，构建高拟真、有记忆边界、有真实矛盾性格的个人数字分身 Agent。

> 完整技能定义与 AI 助手操作规范请参见 [SKILL.md](./SKILL.md)；跨平台接入方式请参见 [references/cross_platform_usage_guide.md](./references/cross_platform_usage_guide.md)。  
> **人物本体素材采集指南**：[MVP 最小可用版（1小时快速跑通）](./references/collection_guide_mvp.md) ｜ [Pro 全面升级版（六维记忆 + 6大情绪声纹 + 多表情视频 + 跨50年归档）](./references/collection_guide_pro.md)。

---

## 核心特性

- **六维人物记忆拆分 (`engine/memory_store.py`)**
  1. 人物本体亲历事实库 (`mem_self_facts`)
  2. 人物关系图谱与未亲历他人事实库 (`mem_relations` / `mem_related_person_facts`，强制记录 `epistemic_source` 获知途径)
  3. 所处时空与时代背景库 (`mem_spatiotemporal`)
  4. 人物本体知识与生活技能库 (`mem_personal_knowledge`，标注当前掌握度 `proficiency_now`)
  5. 分身交互信息库 (`mem_twin_interactions`，防跨模式污染)
  6. 认知盲区边界库 (`mem_ignorance_boundaries`，拦截大模型全知幻觉)
- **三层立体人格建模 (`engine/persona_store.py`)**
  - 最高优先级：**反逻辑执念与双标偏好 (`persona_quirks_overrides`)**
  - 中优先级：**情境-反应行为判例库 (`persona_behavioral_cases`)**
  - 基础层：**底层性格底色 + 真实口语原话库 + AI 套话黑名单**
- **四模式隔离对话路由 (`engine/mode_router.py`)**
  - 支持 `纯LLM` / `LLM+记忆` / `LLM+人格` / `完整复刻（六维记忆+人格执念+多情绪声纹）` 四模式一键切换与会话隔离；
  - **多对话人称呼自动识别**：基于 `mem_relations` 动态识别提问者身份，切换对话人时自动开启新会话，避免不同亲友间的谈话串台。
- **随聊自然语言永久纠偏 (`engine/live_corrector.py`)**
  - 聊天界面直接用自然语言指出事实错误、称呼偏差或语气不对，实时原子更新 SQLite 记忆与人格规则并重答。
- **云端高拟真声纹与双轨视频 (`engine/voice_service.py`, `engine/video_service.py`)**
  - **语音**：默认接入 MiniMax `speech-2.8-hd`（24kHz+ 纯净素材复刻，保留原生声带质感，零本地显存），兼容本地 `GPT-SoVITS v2Pro` / `CosyVoice3 + LoRA`；
  - **视频**：轨 A 保留实时视频插槽（默认播放人物真实高清呼吸/倾听原片，零违和感），轨 B 按需调用阿里云百炼 `wan3.0-video`（默认 720P，**优先使用真实说话视频切片 `reference_video` + 参考语音 `reference_audio` 双参考**，无视频切片时自动回退正面参考照，零本机显存）。
- **跨 50 年年代时间轴与每月 1 号更新提醒 (`engine/era_timeline.py`)**
  - 每次使用新素材重新复刻声音与形象均按时间归档为独立年代快照，永不覆盖历史版本，支持随时切换回人物不同人生阶段的声音与形象。

---

## 目录结构

```text
AI数字分身制作skill/
├── SKILL.md                                  # 技能主说明（Antigravity / Codex / Claude Code 标准入口）
├── README.md                                 # 仓库说明文档
├── .gitignore                                # 防止本地缓存、数据库、密钥与媒体文件误提交
├── engine/                                   # 核心 Python 引擎模块
│   ├── config.py                             # 通用配置与 AgentManifest 定义
│   ├── memory_store.py                       # 六维记忆 SQLite 存储与检索
│   ├── persona_store.py                      # 三层人格与口语原话库
│   ├── mode_router.py                        # 四模式路由与多对话人自动识别
│   ├── live_corrector.py                     # 随聊自然语言实时纠偏编译器
│   ├── era_timeline.py                       # 跨 50 年年代快照与每月 1 号提醒
│   ├── batch_extractor.py                    # DeepSeek 批量多维记忆/原话萃取管线
│   ├── speaker_diarizer.py                   # CAM++ 声纹分离与转写工具
│   ├── voice_service.py                      # 云端/本地多情绪流式语音服务
│   ├── video_service.py                      # 双轨视频调度（实时占位 + 云端 Wan 3.0 720P 视频切片优先）
│   ├── video_worker_daemon.py                # 可选本地实时视频常驻 Worker 接口
│   ├── media_interfaces.py                   # 多模态资产与环境检测接口
│   └── llm_client.py                         # OpenAI 兼容大模型客户端
├── studio/                                   # 可视化本地工作台
│   ├── workbench_server.py                   # 轻量 HTTP 服务端（支持 TWIN_AGENT_DIR 切换实例）
│   └── workbench.html                        # 四模式对话、语音视频、纠偏与年代管理前端
├── scripts/
│   ├── create_new_twin.py                    # 一键初始化任意新人物数字分身脚手架
│   └── configure_providers.py                # 交互式三大 AI 模型提供商与模型自选配置向导
├── references/
│   ├── collection_guide_mvp.md               # 人物本体素材采集指南（MVP 最小可用版）
│   ├── collection_guide_pro.md               # 人物本体素材采集指南（Pro 全面升级版）
│   ├── memory_and_modes_spec.md              # 六维记忆与四模式隔离详细规范
│   └── cross_platform_usage_guide.md         # Antigravity / Codex / Claude Code / 豆包使用指南
└── templates/
    └── scene_and_quirk_card.template.md      # 引导式“反逻辑执念卡”与行为判例采集模板
```

---

## 快速开始

### 1. 环境准备与三模型提供商自选配置

- Python 3.10+
- 运行交互式配置向导，**自行选择或输入**以下 3 项能力的模型提供商、模型名称与 API Key（配置保存在本地私有 `.runtime/` 目录，**切勿提交到公开仓库**）：
  ```bash
  python scripts/configure_providers.py
  ```
  - **大模型（LLM）** -> `.runtime/llm_config.json`：支持任意 OpenAI 兼容厂商与模型（如 DeepSeek `deepseek-chat` / `deepseek-flash`、阿里云百炼、豆包、OpenAI 或自定义）；
  - **声音克隆/多情绪语音（TTS）** -> `.runtime/voice_config.json`：支持 MiniMax（`speech-2.8-hd`）、阿里云百炼（`cosyvoice-v3.5-plus`）、本地 GPU（`CosyVoice3` / `GPT-SoVITS`）或自定义；
  - **轨 B 精品视频（Video）** -> `.runtime/video_config.json`：支持阿里云百炼（`wan3.0-video` 720P / `happywan`）、仅使用轨 A 本地底板，或自定义。

### 2. 一键初始化新人物数字分身

```bash
python scripts/create_new_twin.py \
  --name "爷爷" \
  --age 78 \
  --dialect "普通话带江南口音" \
  --interlocutor "孙子"
```

命令会在同级 `agents/<人物>的AI数字分身agent/` 下自动生成：
- 独立六维记忆与人格 SQLite 数据库；
- `agent_manifest.json` 人物配置清单；
- 首版年代快照与《首次素材采集访谈提纲.md》。

### 3. 启动可视化工作台

```bash
# 可通过环境变量指定要加载的分身实例目录（不设置则自动发现 agents/ 下首个分身）
# Windows PowerShell:
$env:TWIN_AGENT_DIR = "/path/to/agents/<人物>的AI数字分身agent"
python studio/workbench_server.py
```

启动后在浏览器访问 `http://127.0.0.1:8788` 即可进行四模式对话、多对话人自动识别测试、语音朗读、随聊纠偏与年代快照管理。

---

## 隐私与安全声明

本仓库仅包含**通用框架、引擎代码、工作台与文档模板**，不包含任何个人真实数据、音视频素材、数据库或 API 密钥。使用本 Skill 制作个人或亲友数字分身时，请务必将生成的 `agents/` 实例目录与 `.runtime/` 密钥目录保持在本地私有存储中。
