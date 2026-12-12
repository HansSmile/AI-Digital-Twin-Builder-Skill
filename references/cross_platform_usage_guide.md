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

## 2. 纯云端最小配置清单（零本地显卡也可运行）

在工作区 `.runtime/` 下配置 3 个轻量 JSON（均已被 `.gitignore` 隔离，绝不入库泄露）：

1. **`.runtime/llm_config.json`**（大脑与记忆提炼 — DeepSeek）：
   ```json
   {
     "api_key": "sk-你的DeepSeek密钥",
     "base_url": "https://api.deepseek.com",
     "model": "deepseek-chat"
   }
   ```
2. **`.runtime/minimax_config.json`**（高拟真云端声纹 — MiniMax `speech-2.8-hd`）：
   ```json
   {
     "api_key": "你的MiniMax密钥",
     "base_url": "https://api.minimaxi.com",
     "model": "speech-2.8-hd",
     "voice_id": "复刻生成的voice_id",
     "provider": "minimax"
   }
   ```
3. **`.runtime/dashscope_config.json`**（按需云端 720P 精品视频 — 阿里云百炼 `wan3.0-video`，优先视频切片 `reference_video` + 原声双参考）：
   ```json
   {
     "api_key": "sk-sp-你的百炼TokenPlan密钥",
     "token_plan_base_url": "https://token-plan.cn-beijing.maas.aliyuncs.com",
     "hq_video_model": "wan3.0-video",
     "hq_video_resolution": "720P"
   }
   ```

---

## 3. 长期维护与跨 50 年资产迁移规范
- **每月 1 号例行迭代**：当工作台弹出月度更新提醒时，若有新拍的清晰录像/照片，运行声纹复刻后在工作台右上角点 **「➕ 归档新年代」**，系统自动以时间轴顺序保存为独立快照（如 `era_2027_01_age60`、`era_2035_05_age68`）；
- **单文件夹打包备份**：每个数字分身的所有核心灵魂与多年代资产全部集中在 `agents/<人物>的AI数字分身agent/` 下（数据库 + 年代清单 + 精选参考音视频），拷贝该目录即可完整迁移到任意新电脑或云端服务器。
