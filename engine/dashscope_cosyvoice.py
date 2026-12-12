"""
阿里云百炼标准 API · CosyVoice v3.5 声音复刻与 WebSocket 语音合成客户端（零第三方依赖）。

核心能力：
1. `enroll_voice`：通过百炼标准 API (`/api/v1/services/audio/tts/customization`) 复刻 CosyVoice v3.5 专属音色
   （支持自动 OSS 临时上传获取公网可访问 URL，并轮询 `query_voice` 直到 `OK`）；
2. `synthesize_wav`：纯 Python 标准库实现 RFC6455 TLS WebSocket 客户端直连
   `wss://dashscope.aliyuncs.com/api-ws/v1/inference`（绕过本地代理），支持 `cosyvoice-v3.5-plus` / `cosyvoice-v3.5-flash`
   输出 24kHz WAV 音频，支持语速 (`rate`)、音量 (`volume`)、音高 (`pitch`) 多情绪微调。
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import socket
import ssl
import struct
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class _SimpleWSSClient:
    """零依赖 RFC6455 TLS WebSocket 轻量客户端（直连，不走系统代理）。"""

    def __init__(self, host: str, path: str, headers: Dict[str, str], timeout: float = 45.0) -> None:
        self.host = host
        self.path = path
        self.headers = headers
        self.timeout = timeout
        self.sock: Optional[ssl.SSLSocket] = None

    def connect(self) -> None:
        raw = socket.create_connection((self.host, 443), timeout=self.timeout)
        ctx = ssl.create_default_context()
        self.sock = ctx.wrap_socket(raw, server_hostname=self.host)
        self.sock.settimeout(self.timeout)

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            f"GET {self.path} HTTP/1.1",
            f"Host: {self.host}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in self.headers.items():
            lines.append(f"{k}: {v}")
        req_bytes = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")
        self.sock.sendall(req_bytes)

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed unexpectedly")
            buf += chunk
        header_block = buf.split(b"\r\n\r\n", 1)[0].decode("utf-8", errors="replace")
        if "101" not in header_block.splitlines()[0]:
            raise ConnectionError(f"WebSocket handshake failed: {header_block}")

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        out = bytearray()
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise ConnectionError("WebSocket connection closed while reading")
            out.extend(chunk)
        return bytes(out)

    def send_text(self, text: str) -> None:
        assert self.sock is not None
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])  # FIN=1, opcode=1 (text)
        plen = len(payload)
        if plen < 126:
            header.append(0x80 | plen)
        elif plen < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", plen))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", plen))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _send_pong(self, payload: bytes) -> None:
        assert self.sock is not None
        mask = os.urandom(4)
        header = bytearray([0x8A, 0x80 | len(payload)]) + bytearray(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_frame(self) -> Tuple[int, bytes]:
        """读取完整消息（自动合并分片帧、自动回复 ping），返回 (opcode, payload)。"""
        msg_opcode: Optional[int] = None
        fragments: List[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            plen = b2 & 0x7F
            if plen == 126:
                plen = struct.unpack("!H", self._recv_exact(2))[0]
            elif plen == 127:
                plen = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(plen) if plen > 0 else b""
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))

            if opcode == 0x9:  # ping
                self._send_pong(data)
                continue
            if opcode == 0x8:  # close
                return 0x8, data
            if opcode != 0x0:
                msg_opcode = opcode
            fragments.append(data)
            if fin:
                return (msg_opcode if msg_opcode is not None else 0x2), b"".join(fragments)

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None


class DashScopeCosyVoiceClient:
    """阿里云百炼标准 API · CosyVoice v3.5 复刻与合成客户端。"""

    def __init__(
        self,
        api_key: str,
        model: str = "cosyvoice-v3.5-plus",
        base_url: str = "https://dashscope.aliyuncs.com",
        ws_host: str = "dashscope.aliyuncs.com",
    ) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.ws_host = ws_host
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post_json(self, url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DashScope HTTP {exc.code}: {detail}") from exc

    def _upload_to_temp_oss(self, file_path: Path, model_name: str = "voice-enrollment") -> str:
        """通过百炼标准临时 OSS 上传接口获取可供复刻接口读取的 URL。"""
        url = f"{self.base_url}/api/v1/uploads?action=getPolicy&model={model_name}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="GET",
        )
        with self._opener.open(req, timeout=30) as resp:
            policy = json.loads(resp.read().decode("utf-8"))["data"]

        upload_dir = policy["upload_dir"].rstrip("/")
        object_key = f"{upload_dir}/{file_path.name}"
        boundary = f"----DashScopeOSS{uuid.uuid4().hex}"
        fields = [
            ("OSSAccessKeyId", policy["oss_access_key_id"]),
            ("Signature", policy["signature"]),
            ("policy", policy["policy"]),
            ("key", object_key),
            ("x-oss-object-acl", policy.get("x_oss_object_acl", "private")),
            ("x-oss-forbid-overwrite", str(policy.get("x_oss_forbid_overwrite", "true")).lower()),
            ("success_action_status", "200"),
        ]
        parts: List[bytes] = []
        for k, v in fields:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )
        mime = mimetypes.guess_type(str(file_path))[0] or "audio/wav"
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        )
        parts.append(file_path.read_bytes())
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

        up_req = urllib.request.Request(
            policy["upload_host"],
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with self._opener.open(up_req, timeout=120) as resp:
            if resp.status not in (200, 204):
                raise RuntimeError(f"OSS upload failed: HTTP {resp.status}")
        return f"oss://{object_key}"

    def enroll_voice(
        self,
        wav_path: Path,
        prefix: str,
        target_model: Optional[str] = None,
        wait_ready_sec: float = 180.0,
    ) -> str:
        """复刻 CosyVoice v3.5 专属音色，等待云端审核/建模就绪后返回 voice_id。"""
        tmodel = (target_model or self.model).strip()
        clean_prefix = "".join(c for c in prefix.lower() if c.isalnum())[:10] or "twin"

        # 先尝试 Data URI，若接口要求 URL 则自动走临时 OSS 上传
        b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
        data_uri = f"data:audio/wav;base64,{b64}"
        api_url = f"{self.base_url}/api/v1/services/audio/tts/customization"

        res: Optional[Dict[str, Any]] = None
        last_err: Optional[Exception] = None
        for attempt_url, extra_hdr in (
            (data_uri, {}),
            (None, {"X-DashScope-OssResourceResolve": "enable"}),
        ):
            audio_ref = attempt_url or self._upload_to_temp_oss(wav_path, model_name=tmodel)
            payload = {
                "model": "voice-enrollment",
                "input": {
                    "action": "create_voice",
                    "target_model": tmodel,
                    "prefix": clean_prefix,
                    "url": audio_ref,
                    "language_hints": ["zh"],
                },
            }
            req = urllib.request.Request(
                api_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    **extra_hdr,
                },
                method="POST",
            )
            try:
                with self._opener.open(req, timeout=90) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"create_voice HTTP {exc.code}: {detail}")
                continue
        if res is None:
            raise last_err or RuntimeError("create_voice failed")

        voice_id = (res.get("output") or {}).get("voice_id")
        if not voice_id:
            raise RuntimeError(f"create_voice 未返回 voice_id: {res}")

        # 轮询 query_voice 直到状态为 OK
        t0 = time.time()
        while time.time() - t0 < wait_ready_sec:
            q = self._post_json(
                api_url,
                {"model": "voice-enrollment", "input": {"action": "query_voice", "voice_id": voice_id}},
            )
            st = (q.get("output") or {}).get("status", "")
            if st == "OK":
                return voice_id
            if st in ("UNDEPLOYED", "FAILED"):
                raise RuntimeError(f"CosyVoice 音色复刻失败: {q}")
            time.sleep(3)
        raise TimeoutError(f"等待音色 {voice_id} 就绪超时")

    def synthesize_wav(
        self,
        text: str,
        voice_id: str,
        out_wav: Path,
        *,
        model: Optional[str] = None,
        rate: float = 1.0,
        volume: int = 55,
        pitch: float = 1.0,
        sample_rate: int = 24000,
    ) -> Path:
        """通过百炼标准 WebSocket 接口调用 CosyVoice v3.5 合成 24kHz WAV。"""
        task_id = uuid.uuid4().hex
        use_model = (model or self.model).strip()
        ws = _SimpleWSSClient(
            host=self.ws_host,
            path="/api-ws/v1/inference",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=60.0,
        )
        audio_chunks: List[bytes] = []
        ws.connect()
        try:
            # 1. 发送 run-task
            ws.send_text(
                json.dumps(
                    {
                        "header": {
                            "action": "run-task",
                            "task_id": task_id,
                            "streaming": "duplex",
                        },
                        "payload": {
                            "task_group": "audio",
                            "task": "tts",
                            "function": "SpeechSynthesizer",
                            "model": use_model,
                            "parameters": {
                                "text_type": "PlainText",
                                "voice": voice_id,
                                "format": "pcm",
                                "sample_rate": sample_rate,
                                "volume": int(volume),
                                "rate": float(rate),
                                "pitch": float(pitch),
                            },
                            "input": {},
                        },
                    },
                    ensure_ascii=False,
                )
            )

            sent_text = False
            while True:
                opcode, data = ws.recv_frame()
                if opcode == 0x8:
                    break
                if opcode == 0x2:
                    audio_chunks.append(data)
                elif opcode == 0x1:
                    evt = json.loads(data.decode("utf-8"))
                    ev_name = (evt.get("header") or {}).get("event", "")
                    if ev_name == "task-started" and not sent_text:
                        sent_text = True
                        ws.send_text(
                            json.dumps(
                                {
                                    "header": {
                                        "action": "continue-task",
                                        "task_id": task_id,
                                        "streaming": "duplex",
                                    },
                                    "payload": {"input": {"text": text}},
                                },
                                ensure_ascii=False,
                            )
                        )
                        ws.send_text(
                            json.dumps(
                                {
                                    "header": {
                                        "action": "finish-task",
                                        "task_id": task_id,
                                        "streaming": "duplex",
                                    },
                                    "payload": {"input": {}},
                                },
                                ensure_ascii=False,
                            )
                        )
                    elif ev_name == "task-finished":
                        break
                    elif ev_name == "task-failed":
                        err_msg = (evt.get("header") or {}).get("error_message") or str(evt)
                        raise RuntimeError(f"CosyVoice v3.5 合成失败: {err_msg}")
        finally:
            ws.close()

        raw_audio = b"".join(audio_chunks)
        if not raw_audio:
            raise RuntimeError("CosyVoice v3.5 未返回任何音频数据")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        # 用标准 RIFF WAV 头封装 16bit 单声道 PCM，避免流式 WAV 头 0xFFFFFFFF 长度导致时长显示异常
        import wave
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_audio)
        return out_wav
