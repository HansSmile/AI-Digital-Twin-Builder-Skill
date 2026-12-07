"""
声纹合成与双轨视频渲染抽象层 (Voice & Dual-Track Video Interfaces)。

在阶段1完成归档路径绑定与统一协议定义，供阶段4（多情绪流式声纹）与阶段5（实时对话视频 vs 离线高清视频）无缝接入：
- 声纹引擎：绑定 D:\\Antigravity\\AI数字分身\\shared_models\\CosyVoice3 与人物多情绪参考干声
- 视频路线 A（实时对话模式）：倾听呼吸循环底片 + 低延迟口型驱动（MuseTalk / LivePortrait 路线）
- 视频路线 B（离线高质量成片模式）：LatentSync 1.6 精修管线（nativecrop 稳定配置）
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

from .config import SHARED_MODELS_ROOT


class VideoRenderMode(str, Enum):
    """视频层两条可选渲染路线。"""

    AUDIO_ONLY = "audio_only"               # 仅语音通话（不渲染视频）
    REALTIME_STREAM = "realtime_stream"     # 路线A：实时音视频聊天（倾听底片切换 + 低延迟口型驱动）
    OFFLINE_HIGH_QUALITY = "offline_hq"     # 路线B：输入话题/互动后异步生成高质量视频（LatentSync 1.6）


@dataclass
class VoiceSynthesisRequest:
    """多情绪声纹合成请求包。"""

    text: str
    emotion_tag: str = "calm"
    prosody_instruction: str = "[自然口语节奏]"
    reference_wav_path: Optional[Path] = None
    reference_prompt_text: str = ""
    speed: float = 1.0


@dataclass
class VideoRenderRequest:
    """双轨视频渲染请求包。"""

    audio_wav_path: Path
    render_mode: VideoRenderMode
    emotion_tag: str = "calm"
    visual_gesture_hint: str = ""
    speaking_plate_video: Optional[Path] = None
    listening_plate_video: Optional[Path] = None
    output_mp4_path: Optional[Path] = None


def check_archived_model_readiness(agent_root: Path) -> Dict[str, bool]:
    """检查 D 盘统一归档目录中的核心声纹、视频模型及人物参考样本是否就位。"""
    cosy_dir = SHARED_MODELS_ROOT / "CosyVoice3"
    latentsync_dir = SHARED_MODELS_ROOT / "LatentSync-1.6"
    video_common = SHARED_MODELS_ROOT / "video_common"
    vendor_dir = SHARED_MODELS_ROOT / "vendor"
    mother_media = agent_root / "media"

    return {
        "cosyvoice3_weights": (cosy_dir / "llm.pt").exists() and (cosy_dir / "flow.pt").exists(),
        "latentsync16_unet": (latentsync_dir / "latentsync_unet.pt").exists(),
        "video_sd_vae": (video_common / "video_backbones" / "sd-vae").exists(),
        "musetalk_weights": (video_common / "video_backbones" / "musetalk").exists(),
        "vendor_repos": (vendor_dir / "CosyVoice").exists() and (vendor_dir / "LatentSync").exists(),
        "extracted_audio_tracks": any((mother_media / "audio_tracks").glob("*_mono24k.wav"))
        if (mother_media / "audio_tracks").exists()
        else False,
        "selected_voice_ref": (mother_media / "voice_refs" / "candidates" / "voice_jilin_reference.wav").exists(),
        "selected_video_plate": (mother_media / "video_refs" / "video_closeup_v6" / "source.mp4").exists(),
    }
