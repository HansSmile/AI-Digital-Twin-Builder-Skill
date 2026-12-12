"""
云端大模型客户端（默认适配 DeepSeek API，兼容任意 OpenAI Chat Completions 协议接口）。

零第三方强依赖（基于标准库 urllib.request 实现 HTTP 与 SSE 流式解析），
开箱即用，支持结构化 JSON 输出与低延迟流式分句回调。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterator, List, Optional

from .config import LLMConfig, load_llm_config


class LLMClientError(RuntimeError):
    """大模型接口调用异常。"""


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """从模型返回文本中稳健提取 JSON 对象（兼容包裹在 ```json 代码块中的情形）。"""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1 and last > first:
            text = text[first : last + 1]
    return json.loads(text)


class DeepSeekClient:
    """DeepSeek 云端大模型客户端。"""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or load_llm_config()

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_reasoner: bool = False,
    ) -> str:
        if not self.config.is_configured:
            raise LLMClientError(
                "尚未配置 DeepSeek API Key。请在环境变量 DEEPSEEK_API_KEY 或 "
                ".runtime/llm_config.json 中填入有效密钥。"
            )

        model_name = self.config.reasoner_model if use_reasoner else self.config.model
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        if not use_reasoner:
            payload["temperature"] = (
                self.config.temperature if temperature is None else temperature
            )
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            # 百炼 deepseek-v4.1-flash 等混合思考模型关闭思考过程以降低对话首字延迟
            if "deepseek-v4" in model_name or "dashscope.aliyuncs.com" in self.config.base_url:
                payload["enable_thinking"] = False

        req = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                with opener.open(req, timeout=self.config.timeout_seconds) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                raise LLMClientError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    import time
                    time.sleep(0.8 * (attempt + 1))
                    continue
        if last_err is not None:
            reason = getattr(last_err, "reason", str(last_err))
            raise LLMClientError(f"DeepSeek 网络连接失败: {reason}") from last_err

        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(f"DeepSeek 响应结构异常: {body}") from exc

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.4,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        eff_max_tokens = max_tokens or max(self.config.max_tokens, 1536)
        raw = self.chat(
            messages,
            json_mode=True,
            temperature=temperature,
            max_tokens=eff_max_tokens,
        )
        if raw and raw.strip():
            try:
                return extract_json_object(raw)
            except json.JSONDecodeError:
                pass

        # 防御性重试：若受限 json_object 解码器偶发返回空串或截断，退回非强制 json_mode 重试一次
        raw_retry = self.chat(
            messages,
            json_mode=False,
            temperature=temperature,
            max_tokens=eff_max_tokens,
        )
        if not raw_retry or not raw_retry.strip():
            raise LLMClientError("云端大模型返回了空内容，请稍后重试。")
        try:
            return extract_json_object(raw_retry)
        except json.JSONDecodeError:
            return {"reply_text": raw_retry.strip()}

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        on_sentence: Optional[Callable[[str], None]] = None,
    ) -> Iterator[str]:
        """SSE 流式输出，并支持按句号/问号/叹号实时切分回调给流式 TTS。"""
        if not self.config.is_configured:
            raise LLMClientError("尚未配置 DeepSeek API Key。")

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        req = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        sentence_buf = ""
        punct_Endings = ("。", "！", "？", "；", "\n", "!", "?")
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk_obj = json.loads(data_str)
                    delta = chunk_obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if delta:
                        sentence_buf += delta
                        yield delta
                        if on_sentence and any(p in sentence_buf for p in punct_Endings):
                            on_sentence(sentence_buf.strip())
                            sentence_buf = ""
                if on_sentence and sentence_buf.strip():
                    on_sentence(sentence_buf.strip())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(f"DeepSeek Stream HTTP {exc.code}: {detail}") from exc
