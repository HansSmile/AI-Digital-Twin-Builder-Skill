# `AI数字分身制作skill` 跨平台使用与部署指南

本技能包采用标准 `SKILL.md` + 零外部强依赖 Python 核心引擎设计，支持直接导入以下四大 AI 平台协作使用：

---

## 1. 在不同 AI 助手中如何加载

| 平台 | 加载方式 | 推荐起始指令 |
| :--- | :--- | :--- |
| **Antigravity** | 将 `AI数字分身制作skill/` 放入工作区或全局 skills 目录 | 「读取 `AI数字分身制作skill/SKILL.md`，帮我为我父亲创建一个新的 AI 数字分身」 |
| **Claude Code** | 将本目录复制到 `~/.claude/skills/ai-digital-twin/` 或项目 `.claude/skills/` | `/ai-digital-twin 帮我按标准6步流程制作一位新人物的数字分身` |
| **Codex** | 将本目录置于仓库中并在 `AGENTS.md` 引用 `AI数字分身制作skill/SKILL.md` | 「严格遵循 `AI数字分身制作skill/SKILL.md` 运行 `scripts/create_new_twin.py` 并引导我采集素材」 |
| **豆包（Doubao）** | 上传 `SKILL.md` + `templates/scene_and_quirk_card.template.md` 作为知识库/系统提示词 | 「你现在是 AI 数字分身采集引导师，请按 `SKILL.md` 的访谈流程一问一答帮我整理家人的六维记忆与反逻辑执念卡」 |

---

## 2. 三大模型提供商与模型自选配置（零本地显卡也可运行）

推荐直接运行交互式配置向导，按提示为三大能力**自行选择或输入**模型提供商、模型名称与 API Key（配置文件均保存在 `.runtime/` 私有目录，绝不入库泄露）：
```bash
python scripts/configure_providers.py
```

向导会自动生成以下 3 份配置文件（同时兼容旧版 `minimax_config.json` / `dashscope_config.json`）：

1. **`.runtime/llm_config.json`**（对话与记忆提取大模型 — 支持任意 OpenAI 兼容厂商与模型）：
   ```json
   {
     "provider": "deepseek / dashscope / volcengine / openai / 自定义",
     "api_key": "你的大模型 API Key",
     "base_url": "对应厂商的 OpenAI 兼容 Base URL",
     "model": "你选择的模型名称（如 deepseek-chat / deepseek-flash / qwen-plus 等）"
   }
   ```
2. **`.runtime/voice_config.json`**（声音克隆与多情绪语音合成 — 支持 MiniMax / 阿里云百炼 CosyVoice v3.5 / 本地 GPU / 自定义）：
   ```json
   {
     "provider": "minimax / dashscope_cosyvoice / local_cosyvoice / 自定义",
     "api_key": "你的语音厂商 API Key（本地模式可留空）",
     "base_url": "对应语音服务 Base URL",
     "model": "你选择的语音模型（如 speech-2.8-hd / cosyvoice-v3.5-plus）",
     "voice_id": "复刻生成的专属 voice_id"
   }
   ```
3. **`.runtime/video_config.json`**（按需云端精品视频 — 支持阿里云百炼 / 暂不启用 `none` / 自定义）：
   ```json
   {
     "provider": "dashscope / none / 自定义",
     "api_key": "你的视频厂商 API Key",
     "token_plan_base_url": "对应视频服务 Base URL（如 https://token-plan.cn-beijing.maas.aliyuncs.com）",
     "hq_video_model": "你选择的视频模型（如 wan3.0-video / happywan）",
     "hq_video_resolution": "720P"
   }
   ```

---

## 3. 长期维护与跨 50 年资产迁移规范
- **每月 1 号例行迭代**：当工作台弹出月度更新提醒时，若有新拍的清晰录像/照片，运行声纹复刻后在工作台右上角点 **「➕ 归档新年代」**，系统自动以时间轴顺序保存为独立快照（如 `era_2027_01_age60`、`era_2035_05_age68`）；
- **单文件夹打包备份**：每个数字分身的所有核心灵魂与多年代资产全部集中在 `agents/<人物>的AI数字分身agent/` 下（数据库 + 年代清单 + 精选参考音视频），拷贝该目录即可完整迁移到任意新电脑或云端服务器。
