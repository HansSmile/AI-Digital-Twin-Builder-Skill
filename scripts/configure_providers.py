"""
交互式三模型提供商与模型配置向导 (configure_providers.py)。

让用户自行选择或自定义输入以下 3 项 AI 能力的模型提供商、模型名称与 API 配置：
  1. 对话与记忆提取大模型 (LLM)          -> .runtime/llm_config.json
  2. 声音克隆与多情绪语音合成 (TTS)       -> .runtime/voice_config.json (兼容同步 minimax_config.json)
  3. 轨 B 精品视频生成 (Video)            -> .runtime/video_config.json (兼容同步 dashscope_config.json)

支持两种模式：
  - 交互式引导（默认）：python scripts/configure_providers.py
  - 非交互式命令行参数（适合 AI 助手在向用户确认选择后一键写入）：
      python scripts/configure_providers.py \
        --llm-provider deepseek --llm-base-url https://api.deepseek.com --llm-model deepseek-flash \
        --tts-provider dashscope_cosyvoice --tts-model cosyvoice-v3.5-plus \
        --video-provider dashscope --video-model wan3.0-video --video-resolution 720P
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

SKILL_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SKILL_DIR.parent
RUNTIME_DIR = WORKSPACE_ROOT / ".runtime"


LLM_PRESETS: List[Tuple[str, str, str, str]] = [
    ("deepseek", "DeepSeek 官方", "https://api.deepseek.com", "deepseek-chat"),
    ("deepseek", "DeepSeek 官方（V4.1 Flash 高速多模态）", "https://api.deepseek.com", "deepseek-flash"),
    ("dashscope", "阿里云百炼（通义千问 / DeepSeek 托管）", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    ("volcengine", "火山引擎方舟（豆包大模型）", "https://ark.cn-beijing.volces.com/api/v3", "doubao-1-5-pro-32k"),
    ("openai", "OpenAI 官方 / 兼容代理", "https://api.openai.com/v1", "gpt-4.1-mini"),
    ("custom", "自定义其他厂商与模型（OpenAI 兼容接口）", "", ""),
]

TTS_PRESETS: List[Tuple[str, str, str, str]] = [
    ("minimax", "MiniMax 云端高拟真声纹（长母带推荐）", "https://api.minimaxi.com", "speech-2.8-hd"),
    ("dashscope_cosyvoice", "阿里云百炼 CosyVoice v3.5（单 Key 全百炼推荐）", "https://dashscope.aliyuncs.com", "cosyvoice-v3.5-plus"),
    ("local_cosyvoice", "本地开源 GPU 引擎（CosyVoice3 / GPT-SoVITS，无需云端 Key）", "", "CosyVoice3-0.5B"),
    ("custom", "自定义其他云端语音厂商与模型", "", ""),
]

VIDEO_PRESETS: List[Tuple[str, str, str, str, str]] = [
    ("dashscope", "阿里云百炼 Wan 3.0（默认 720P，优先视频切片参考）", "https://token-plan.cn-beijing.maas.aliyuncs.com", "wan3.0-video", "720P"),
    ("dashscope", "阿里云百炼 HappyWan（最长 45 秒全模态参考）", "https://token-plan.cn-beijing.maas.aliyuncs.com", "happywan", "720P"),
    ("none", "暂不启用云端视频（仅使用轨 A 真实人物视频底板）", "", "", ""),
    ("custom", "自定义其他云端视频厂商与模型", "", "", "720P"),
]


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [默认: {default}]" if default else ""
    val = input(f"{label}{suffix}: ").strip()
    return val if val else default


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_existing(path: Path) -> Dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    return {}


def configure_llm_interactive() -> Dict[str, Any]:
    print("\n=== [1/3] 对话与记忆提取大模型 (LLM) ===")
    for idx, (_, title, _, model) in enumerate(LLM_PRESETS, 1):
        hint = f" (默认模型: {model})" if model else ""
        print(f"  {idx}. {title}{hint}")
    choice = _prompt("请选择编号（直接回车默认 1）", "1")
    try:
        sel = LLM_PRESETS[max(0, min(len(LLM_PRESETS) - 1, int(choice) - 1))]
    except ValueError:
        sel = LLM_PRESETS[-1]

    prov, _, default_url, default_model = sel
    if prov == "custom":
        prov = _prompt("请输入模型提供商标识（如 kimi / zhipu / openrouter / anthropic_proxy）", "custom")
    base_url = _prompt("请输入 API Base URL", default_url)
    model = _prompt("请输入具体模型名称（可自由修改）", default_model)
    existing = _load_existing(RUNTIME_DIR / "llm_config.json")
    api_key = _prompt("请输入 API Key（留空则保留现有值或填占位符）", existing.get("api_key", "YOUR_LLM_API_KEY_HERE"))

    cfg = {
        "provider": prov,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": api_key,
        "temperature": float(existing.get("temperature", 0.7)),
        "max_tokens": int(existing.get("max_tokens", 1024)),
        "timeout_seconds": float(existing.get("timeout_seconds", 60.0)),
    }
    _save_json(RUNTIME_DIR / "llm_config.json", cfg)
    return cfg


def configure_tts_interactive() -> Dict[str, Any]:
    print("\n=== [2/3] 声音克隆与多情绪语音合成 (TTS) ===")
    for idx, (_, title, _, model) in enumerate(TTS_PRESETS, 1):
        hint = f" (默认模型: {model})" if model else ""
        print(f"  {idx}. {title}{hint}")
    choice = _prompt("请选择编号（直接回车默认 1）", "1")
    try:
        sel = TTS_PRESETS[max(0, min(len(TTS_PRESETS) - 1, int(choice) - 1))]
    except ValueError:
        sel = TTS_PRESETS[-1]

    prov, _, default_url, default_model = sel
    if prov == "custom":
        prov = _prompt("请输入语音厂商标识（如 volcengine_tts / elevenlabs / fishaudio）", "custom")
    model = _prompt("请输入语音模型名称（可自由修改）", default_model)
    existing = _load_existing(RUNTIME_DIR / "voice_config.json")
    if prov == "local_cosyvoice":
        cfg = {"provider": "local_cosyvoice", "model": model}
        _save_json(RUNTIME_DIR / "voice_config.json", cfg)
        return cfg

    base_url = _prompt("请输入语音 API Base URL", default_url or existing.get("base_url", ""))
    api_key = _prompt("请输入语音 API Key（留空则填占位符）", existing.get("api_key", "YOUR_TTS_API_KEY_HERE"))
    voice_id = _prompt("请输入已复刻的 voice_id（尚未复刻可直接回车留空）", existing.get("voice_id", ""))
    cfg: Dict[str, Any] = {
        "provider": prov,
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": api_key,
        "voice_id": voice_id,
    }
    if prov == "minimax":
        group_id = _prompt("请输入 MiniMax Group ID（可选）", existing.get("group_id", ""))
        if group_id:
            cfg["group_id"] = group_id
        _save_json(RUNTIME_DIR / "minimax_config.json", cfg)
    _save_json(RUNTIME_DIR / "voice_config.json", cfg)
    return cfg


def configure_video_interactive() -> Dict[str, Any]:
    print("\n=== [3/3] 轨 B 精品视频生成 (Video) ===")
    for idx, (_, title, _, model, res) in enumerate(VIDEO_PRESETS, 1):
        hint = f" (默认: {model} {res})" if model else ""
        print(f"  {idx}. {title}{hint}")
    choice = _prompt("请选择编号（直接回车默认 1）", "1")
    try:
        sel = VIDEO_PRESETS[max(0, min(len(VIDEO_PRESETS) - 1, int(choice) - 1))]
    except ValueError:
        sel = VIDEO_PRESETS[-1]

    prov, _, default_url, default_model, default_res = sel
    if prov == "none":
        cfg = {"provider": "none", "hq_video_model": "", "hq_video_resolution": ""}
        _save_json(RUNTIME_DIR / "video_config.json", cfg)
        return cfg

    if prov == "custom":
        prov = _prompt("请输入视频厂商标识（如 kling / jimeng / runway / vidu）", "custom")
    model = _prompt("请输入视频模型名称（可自由修改）", default_model)
    resolution = _prompt("请输入默认输出分辨率（如 480P / 720P / 1080P）", default_res or "720P")
    existing = _load_existing(RUNTIME_DIR / "video_config.json") or _load_existing(RUNTIME_DIR / "dashscope_config.json")
    base_url = _prompt("请输入视频 API Base URL", default_url or existing.get("token_plan_base_url", existing.get("base_url", "")))
    api_key = _prompt("请输入视频 API Key（留空则填占位符）", existing.get("api_key", "YOUR_VIDEO_API_KEY_HERE"))

    cfg = {
        "provider": prov,
        "token_plan_base_url": base_url.rstrip("/"),
        "base_url": base_url.rstrip("/"),
        "hq_video_model": model,
        "hq_video_resolution": resolution,
        "api_key": api_key,
    }
    _save_json(RUNTIME_DIR / "video_config.json", cfg)
    if prov == "dashscope":
        ds_existing = _load_existing(RUNTIME_DIR / "dashscope_config.json")
        ds_existing.update(cfg)
        _save_json(RUNTIME_DIR / "dashscope_config.json", ds_existing)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 数字分身三大模型提供商与模型配置向导")
    parser.add_argument("--non-interactive", action="store_true", help="非交互模式，直接按传入参数写入配置文件")
    parser.add_argument("--llm-provider", default="", help="LLM 提供商标识（如 deepseek / dashscope / openai / custom）")
    parser.add_argument("--llm-base-url", default="", help="LLM API Base URL")
    parser.add_argument("--llm-model", default="", help="LLM 模型名称")
    parser.add_argument("--llm-api-key", default="", help="LLM API Key（可选）")
    parser.add_argument("--tts-provider", default="", help="TTS 提供商标识（minimax / dashscope_cosyvoice / local_cosyvoice / custom）")
    parser.add_argument("--tts-base-url", default="", help="TTS API Base URL")
    parser.add_argument("--tts-model", default="", help="TTS 模型名称")
    parser.add_argument("--tts-api-key", default="", help="TTS API Key（可选）")
    parser.add_argument("--tts-voice-id", default="", help="已复刻的声纹 voice_id（可选）")
    parser.add_argument("--video-provider", default="", help="视频提供商标识（dashscope / none / custom）")
    parser.add_argument("--video-base-url", default="", help="视频 API Base URL")
    parser.add_argument("--video-model", default="", help="视频模型名称（如 wan3.0-video / happywan）")
    parser.add_argument("--video-resolution", default="720P", help="默认视频分辨率（如 720P / 480P / 1080P）")
    parser.add_argument("--video-api-key", default="", help="视频 API Key（可选）")
    args = parser.parse_args()

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if args.non_interactive:
        if args.llm_provider or args.llm_model:
            llm_cfg = _load_existing(RUNTIME_DIR / "llm_config.json")
            llm_cfg.update({
                "provider": args.llm_provider or llm_cfg.get("provider", "custom"),
                "base_url": (args.llm_base_url or llm_cfg.get("base_url", "")).rstrip("/"),
                "model": args.llm_model or llm_cfg.get("model", ""),
                "api_key": args.llm_api_key or llm_cfg.get("api_key", "YOUR_LLM_API_KEY_HERE"),
            })
            _save_json(RUNTIME_DIR / "llm_config.json", llm_cfg)
        if args.tts_provider or args.tts_model:
            tts_cfg = _load_existing(RUNTIME_DIR / "voice_config.json")
            tts_cfg.update({
                "provider": args.tts_provider or tts_cfg.get("provider", "custom"),
                "base_url": (args.tts_base_url or tts_cfg.get("base_url", "")).rstrip("/"),
                "model": args.tts_model or tts_cfg.get("model", ""),
                "api_key": args.tts_api_key or tts_cfg.get("api_key", "YOUR_TTS_API_KEY_HERE"),
                "voice_id": args.tts_voice_id or tts_cfg.get("voice_id", ""),
            })
            _save_json(RUNTIME_DIR / "voice_config.json", tts_cfg)
            if tts_cfg["provider"] == "minimax":
                _save_json(RUNTIME_DIR / "minimax_config.json", tts_cfg)
        if args.video_provider or args.video_model:
            vid_cfg = _load_existing(RUNTIME_DIR / "video_config.json")
            vid_cfg.update({
                "provider": args.video_provider or vid_cfg.get("provider", "custom"),
                "token_plan_base_url": (args.video_base_url or vid_cfg.get("token_plan_base_url", "")).rstrip("/"),
                "base_url": (args.video_base_url or vid_cfg.get("base_url", "")).rstrip("/"),
                "hq_video_model": args.video_model or vid_cfg.get("hq_video_model", ""),
                "hq_video_resolution": args.video_resolution or vid_cfg.get("hq_video_resolution", "720P"),
                "api_key": args.video_api_key or vid_cfg.get("api_key", "YOUR_VIDEO_API_KEY_HERE"),
            })
            _save_json(RUNTIME_DIR / "video_config.json", vid_cfg)
        print(f"[OK] 已按用户指定参数更新配置目录: {RUNTIME_DIR}")
        return

    print("============================================================")
    print("  AI 数字分身 · 三大 AI 模型提供商与模型自选配置向导")
    print("  所有配置均保存在本地私有目录 .runtime/，切勿上传公开仓库")
    print("============================================================")
    llm = configure_llm_interactive()
    tts = configure_tts_interactive()
    vid = configure_video_interactive()

    print("\n[OK] 三大模块配置已完成：")
    print(f"  1. LLM   -> provider={llm['provider']}, model={llm['model']} (.runtime/llm_config.json)")
    print(f"  2. TTS   -> provider={tts['provider']}, model={tts.get('model', '')} (.runtime/voice_config.json)")
    print(f"  3. Video -> provider={vid['provider']}, model={vid.get('hq_video_model', '未启用')} {vid.get('hq_video_resolution', '')} (.runtime/video_config.json)")


if __name__ == "__main__":
    main()
