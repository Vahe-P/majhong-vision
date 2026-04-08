"""
麻将语音播报服务
基于 pyttsx3 实现实时语音合成，支持缓存和异步调用
"""
import os
import time
import threading
import subprocess
from pathlib import Path
from typing import Optional, Dict
import pyttsx3


class TTSService:
    """语音合成服务（线程安全）"""

    def __init__(self, output_dir: str = "tts_output", enable_cache: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.enable_cache = enable_cache
        self.cache: Dict[str, str] = {}  # text -> file_path
        self._lock = threading.Lock()

        # 检测 ffmpeg
        self.has_ffmpeg = subprocess.run(
            ["which", "ffmpeg"],
            capture_output=True
        ).returncode == 0

        # 预生成常用麻将牌语音
        if enable_cache:
            self._pregenerate_tiles()

    def _pregenerate_tiles(self):
        """预生成所有麻将牌的语音文件（固定文件名，避免重复生成）"""
        tiles = [
            "一万", "二万", "三万", "四万", "五万", "六万", "七万", "八万", "九万",
            "一条", "二条", "三条", "四条", "五条", "六条", "七条", "八条", "九条",
            "一筒", "二筒", "三筒", "四筒", "五筒", "六筒", "七筒", "八筒", "九筒",
            "东风", "南风", "西风", "北风", "红中", "发财", "白板",
        ]

        print("[TTS] 检查预生成语音文件...")
        generated = 0
        skipped = 0

        for tile in tiles:
            # 使用固定文件名
            safe_name = "".join(c if c.isalnum() else "_" for c in tile)
            fixed_filename = f"tts_{safe_name}_fixed.wav"
            fixed_path = self.output_dir / fixed_filename

            # 检查文件是否已存在
            if fixed_path.exists() and fixed_path.stat().st_size > 0:
                # 文件已存在，加入缓存
                cache_key = f"{tile}_250_1.0"
                self.cache[cache_key] = str(fixed_path)
                skipped += 1
            else:
                # 文件不存在，生成新文件
                self.generate_speech(tile, rate=250, volume=1.0, use_fixed_name=True)
                generated += 1

        print(f"[TTS] 预生成完成：新生成 {generated} 个，跳过 {skipped} 个已存在文件")

    def generate_speech(
        self,
        text: str,
        rate: int = 250,
        volume: float = 1.0,
        use_fixed_name: bool = False
    ) -> Optional[str]:
        """
        生成语音文件（WAV 格式）

        Args:
            text: 要转换的文字
            rate: 语速 (50-400)
            volume: 音量 (0.0-1.0)
            use_fixed_name: 是否使用固定文件名（用于预生成）

        Returns:
            生成的 WAV 文件路径，失败返回 None
        """
        if not text.strip():
            return None

        # 检查缓存
        cache_key = f"{text}_{rate}_{volume}"
        if self.enable_cache and cache_key in self.cache:
            cached_path = self.cache[cache_key]
            if Path(cached_path).exists():
                return cached_path

        try:
            with self._lock:
                # 生成文件名
                safe_name = "".join(c if c.isalnum() else "_" for c in text)[:20]

                if use_fixed_name:
                    # 使用固定文件名
                    output_file = self.output_dir / f"tts_{safe_name}_fixed.wav"
                else:
                    # 使用时间戳文件名
                    timestamp = int(time.time() * 1000)
                    output_file = self.output_dir / f"tts_{safe_name}_{timestamp}.wav"

                # 初始化引擎
                engine = pyttsx3.init()
                engine.setProperty('rate', rate)
                engine.setProperty('volume', volume)

                # 尝试设置中文语音
                voices = engine.getProperty('voices')
                for voice in voices:
                    if 'chinese' in voice.name.lower() or 'zh' in voice.id.lower():
                        engine.setProperty('voice', voice.id)
                        break

                # 生成临时文件
                temp_file = str(output_file) + ".temp.aiff"
                engine.save_to_file(text, temp_file)
                engine.runAndWait()

                # 转换为标准 WAV
                if self.has_ffmpeg and os.path.exists(temp_file):
                    try:
                        subprocess.run(
                            [
                                "ffmpeg", "-i", temp_file,
                                "-acodec", "pcm_s16le",
                                "-ar", "22050",
                                "-y", str(output_file)
                            ],
                            capture_output=True,
                            check=True
                        )
                        os.remove(temp_file)
                    except subprocess.CalledProcessError:
                        # 转换失败，使用原始文件
                        if os.path.exists(temp_file):
                            os.rename(temp_file, str(output_file))
                else:
                    # 没有 ffmpeg，直接使用原始文件
                    if os.path.exists(temp_file):
                        os.rename(temp_file, str(output_file))

                # 验证文件大小
                if output_file.exists():
                    file_size = output_file.stat().st_size
                    if file_size == 0:
                        print(f"[TTS] 警告：生成的文件大小为 0: {output_file}")
                        output_file.unlink()
                        return None

                    # 缓存路径
                    if self.enable_cache:
                        self.cache[cache_key] = str(output_file)

                    return str(output_file)
                else:
                    print(f"[TTS] 文件生成失败: {output_file}")
                    return None

        except Exception as e:
            print(f"[TTS] 生成语音失败: {e}")
            return None

    def generate_async(
        self,
        text: str,
        callback=None,
        rate: int = 250,
        volume: float = 1.0
    ):
        """
        异步生成语音（不阻塞主线程）

        Args:
            text: 要转换的文字
            callback: 完成后的回调函数 callback(file_path)
            rate: 语速
            volume: 音量
        """
        def _worker():
            file_path = self.generate_speech(text, rate, volume)
            if callback:
                callback(file_path)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

    def clear_cache(self):
        """清空缓存"""
        self.cache.clear()

    def cleanup_old_files(self, keep_hours: int = 24):
        """清理旧的语音文件"""
        now = time.time()
        count = 0
        for file in self.output_dir.glob("tts_*.wav"):
            if now - file.stat().st_mtime > keep_hours * 3600:
                try:
                    file.unlink()
                    count += 1
                except Exception:
                    pass
        if count > 0:
            print(f"[TTS] 清理了 {count} 个旧文件")
