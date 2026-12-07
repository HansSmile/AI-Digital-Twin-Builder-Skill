"""全局路径与云端大模型 API 配置加载模块（默认适配 DeepSeek）。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SKILL_ROOT = WORKSPACE_ROOT / "AI数字分身制作skill"
AGENTS_ROOT = WORKSPACE_ROOT / "agents"
SHARED_MODELS_ROOT = WORKSPACE_ROOT / "shared_models"
RUNTIME_CONFIG_DIR = WORKSPACE_ROOT / ".runtime"


@dataclass
class LLMConfig:
    """云端大模型配置（默认使用 DeepSeek OpenAI 兼容接口）。"""

    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    reasoner_model: str = "deepseek-reasoner"
    api_key: str = ""
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout_seconds: float = 60.0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip() and not self.api_key.startswith("YOUR_"))


@dataclass
class AgentManifest:
    """单个 AI 数字分身 Agent 实例清单配置。"""

    agent_id: str
    agent_name: str
    subject_display_name: str
    subject_age: int
    language: str = "汉语"
    dialect: str = ""
    default_mode: int = 4
    default_interlocutor_id: str = "son"
    database_relpath: str = "data/twin_memory.sqlite3"
    raw_source_dir: str = ""
    voice_config: Dict[str, Any] = field(default_factory=dict)
    video_config: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, manifest_path: Path) -> "AgentManifest":
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        known_keys = {
            "agent_id",
            "agent_name",
            "subject_display_name",
            "subject_age",
            "language",
            "dialect",
            "default_mode",
            "default_interlocutor_id",
            "database_relpath",
            "raw_source_dir",
            "voice_config",
            "video_config",
        }
        kwargs = {k: raw[k] for k in known_keys if k in raw}
        kwargs["extra"] = {k: v for k, v in raw.items() if k not in known_keys}
        return cls(**kwargs)

    def save(self, manifest_path: Path) -> None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "subject_display_name": self.subject_display_name,
            "subject_age": self.subject_age,
            "language": self.language,
            "dialect": self.dialect,
            "default_mode": self.default_mode,
            "default_interlocutor_id": self.default_interlocutor_id,
            "database_relpath": self.database_relpath,
            "raw_source_dir": self.raw_source_dir,
            "voice_config": self.voice_config,
            "video_config": self.video_config,
            **self.extra,
        }
        manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def load_llm_config(config_path: Optional[Path] = None) -> LLMConfig:
    """
    按优先级加载大模型配置：
    1. 环境变量 DEEPSEEK_API_KEY / TWIN_LLM_API_KEY / TWIN_LLM_BASE_URL / TWIN_LLM_MODEL
    2. .runtime/llm_config.json 本地私有文件
    """
    RUNTIME_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    target = config_path or (RUNTIME_CONFIG_DIR / "llm_config.json")

    file_data: Dict[str, Any] = {}
    if target.exists():
        file_data = json.loads(target.read_text(encoding="utf-8"))

    api_key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("TWIN_LLM_API_KEY")
        or file_data.get("api_key", "")
    )
    base_url = os.environ.get("TWIN_LLM_BASE_URL") or file_data.get(
        "base_url", "https://api.deepseek.com"
    )
    model = os.environ.get("TWIN_LLM_MODEL") or file_data.get("model", "deepseek-chat")
    reasoner_model = os.environ.get("TWIN_LLM_REASONER_MODEL") or file_data.get(
        "reasoner_model", "deepseek-reasoner"
    )

    return LLMConfig(
        provider=file_data.get("provider", "deepseek"),
        base_url=base_url.rstrip("/"),
        model=model,
        reasoner_model=reasoner_model,
        api_key=api_key.strip(),
        temperature=float(file_data.get("temperature", 0.7)),
        max_tokens=int(file_data.get("max_tokens", 1024)),
        timeout_seconds=float(file_data.get("timeout_seconds", 60.0)),
    )


def ensure_llm_config_template() -> Path:
    """在 .runtime/llm_config.json 生成配置模板（若尚不存在），方便用户填入 DeepSeek Key。"""
    RUNTIME_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    target = RUNTIME_CONFIG_DIR / "llm_config.json"
    if not target.exists():
        template = {
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-chat",
            "reasoner_model": "deepseek-reasoner",
            "api_key": "YOUR_DEEPSEEK_API_KEY_HERE",
            "temperature": 0.7,
            "max_tokens": 1024,
            "timeout_seconds": 60.0,
        }
        target.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
