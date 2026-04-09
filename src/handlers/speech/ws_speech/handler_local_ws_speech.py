import asyncio
import io
import json
from pathlib import Path
import struct
import threading
from typing import Dict, Optional, cast

import aiohttp
import librosa
import numpy as np
import soundfile as sf
from loguru import logger
from pydantic import BaseModel, Field

from chat_engine.common.handler_base import HandlerBase, HandlerBaseInfo, HandlerDataInfo, HandlerDetail
from chat_engine.contexts.handler_context import HandlerContext
from chat_engine.contexts.session_context import SessionContext, SharedStates
from chat_engine.data_models.chat_data.chat_data_model import ChatData
from chat_engine.data_models.chat_data_type import ChatDataType
from chat_engine.data_models.chat_engine_config_data import ChatEngineConfigModel, HandlerBaseConfigModel
from chat_engine.data_models.runtime_data.data_bundle import DataBundle, DataBundleDefinition, DataBundleEntry


class LocalSpeechConfig(HandlerBaseConfigModel, BaseModel):
    ws_url: str = Field(default="ws://localhost:10095")
    llm_url: str = Field(default="")
    sample_rate: int = Field(default=24000)
    input_sample_rate: int = Field(default=16000)
    chunk_size: list[int] = Field(default_factory=lambda: [5, 10, 5])
    chunk_interval: int = Field(default=10)
    wav_name: str = Field(default="oac")
    wav_format: str = Field(default="pcm")
    mode: str = Field(default="2pass")
    itn: bool = Field(default=True)
    hotwords: str = Field(default="")
    user_id: str = Field(default="")
    connect_timeout: float = Field(default=10.0)
    enable_debug_audio_dump: bool = Field(default=False)
    debug_audio_dir: str = Field(default="logs/debug_audio")


class LocalSpeechContext(HandlerContext):
    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.config: Optional[LocalSpeechConfig] = None
        self.shared_states: Optional[SharedStates] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.loop_thread: Optional[threading.Thread] = None
        self.command_queue: Optional[asyncio.Queue] = None
        self.ready_event = threading.Event()
        self.stop_event = threading.Event()
        self.active_speech_id: Optional[str] = None
        self.current_turn_mode: Optional[str] = None
        self.completed_speech_id: Optional[str] = None
        self.pending_text_end = False
        self.received_audio_for_turn = False
        self.audio_transport_mode: Optional[str] = None
        self.audio_container_buffer = bytearray()
        self.received_audio_chunk_count = 0
        self.received_audio_byte_count = 0


class HandlerLocalSpeech(HandlerBase):
    def __init__(self):
        super().__init__()
        self.sample_rate = 24000

    def get_handler_info(self) -> HandlerBaseInfo:
        return HandlerBaseInfo(config_model=LocalSpeechConfig)

    def load(self, engine_config: ChatEngineConfigModel, handler_config: Optional[HandlerBaseConfigModel] = None):
        config = cast(LocalSpeechConfig, handler_config)
        self.sample_rate = config.sample_rate

    def create_context(self, session_context: SessionContext,
                       handler_config: Optional[HandlerBaseConfigModel] = None) -> HandlerContext:
        if not isinstance(handler_config, LocalSpeechConfig):
            handler_config = LocalSpeechConfig()
        context = LocalSpeechContext(session_context.session_info.session_id)
        context.config = handler_config
        context.shared_states = session_context.shared_states
        return context

    def start_context(self, session_context: SessionContext, handler_context: HandlerContext):
        context = cast(LocalSpeechContext, handler_context)
        context.loop_thread = threading.Thread(target=self._run_loop, args=(context,), daemon=True)
        context.loop_thread.start()
        context.ready_event.wait(timeout=5)

    def get_handler_detail(self, session_context: SessionContext,
                           context: HandlerContext) -> HandlerDetail:
        text_definition = DataBundleDefinition()
        text_definition.add_entry(DataBundleEntry.create_text_entry("avatar_text"))

        human_text_definition = DataBundleDefinition()
        human_text_definition.add_entry(DataBundleEntry.create_text_entry("human_text"))

        audio_definition = DataBundleDefinition()
        audio_definition.add_entry(DataBundleEntry.create_audio_entry("avatar_audio", 1, self.sample_rate))

        return HandlerDetail(
            inputs={
                ChatDataType.HUMAN_AUDIO: HandlerDataInfo(type=ChatDataType.HUMAN_AUDIO),
                ChatDataType.HUMAN_TEXT: HandlerDataInfo(type=ChatDataType.HUMAN_TEXT),
            },
            outputs={
                ChatDataType.AVATAR_TEXT: HandlerDataInfo(
                    type=ChatDataType.AVATAR_TEXT,
                    definition=text_definition,
                ),
                ChatDataType.AVATAR_AUDIO: HandlerDataInfo(
                    type=ChatDataType.AVATAR_AUDIO,
                    definition=audio_definition,
                ),
                ChatDataType.HUMAN_TEXT: HandlerDataInfo(
                    type=ChatDataType.HUMAN_TEXT,
                    definition=human_text_definition,
                ),
            }
        )

    def handle(self, context: HandlerContext, inputs: ChatData,
               output_definitions: Dict[ChatDataType, HandlerDataInfo]):
        context = cast(LocalSpeechContext, context)
        if context.command_queue is None or context.loop is None:
            logger.warning("Local speech websocket is not ready yet")
            return

        speech_id = inputs.data.get_meta("speech_id") or context.session_id
        if context.active_speech_id != speech_id:
            context.received_audio_for_turn = False
            context.completed_speech_id = None
            context.audio_transport_mode = None
            context.audio_container_buffer.clear()
            context.received_audio_chunk_count = 0
            context.received_audio_byte_count = 0
        context.active_speech_id = speech_id

        if inputs.type == ChatDataType.HUMAN_AUDIO:
            context.current_turn_mode = "audio"
            audio = inputs.data.get_main_data()
            if audio is None:
                return
            pcm_bytes = self._float_audio_to_pcm16_bytes(audio)
            logger.info("LocalSpeechService send audio chunk: session_id={}, speech_id={}, bytes={}",
                        context.session_id, speech_id, len(pcm_bytes))
            self._enqueue_command(context, {"kind": "audio", "data": pcm_bytes})

            if inputs.data.get_meta("human_speech_end", False):
                context.pending_text_end = True
                logger.info("LocalSpeechService send audio end marker: session_id={}, speech_id={}",
                            context.session_id, speech_id)
                self._enqueue_command(context, {
                    "kind": "json",
                    "data": {
                        "chunk_size": context.config.chunk_size,
                        "wav_name": context.config.wav_name,
                        "is_speaking": False,
                        "chunk_interval": context.config.chunk_interval,
                        "mode": context.config.mode,
                    }
                })
            return

        if inputs.type == ChatDataType.HUMAN_TEXT:
            context.current_turn_mode = "text"
            text = inputs.data.get_main_data()
            if not text:
                return
            context.pending_text_end = True
            payload = self._format_text_payload(context, text)
            logger.info("LocalSpeechService send text message: session_id={}, speech_id={}, payload={}",
                        context.session_id, speech_id, payload)
            self._enqueue_command(context, {
                "kind": "text",
                "data": payload,
            })

    def destroy_context(self, context: HandlerContext):
        context = cast(LocalSpeechContext, context)
        context.stop_event.set()
        if context.loop and context.command_queue:
            try:
                asyncio.run_coroutine_threadsafe(
                    context.command_queue.put({"kind": "close"}),
                    context.loop
                ).result(timeout=2)
            except Exception:
                pass
        if context.loop_thread is not None:
            context.loop_thread.join(timeout=5)

    def _run_loop(self, context: LocalSpeechContext):
        loop = asyncio.new_event_loop()
        context.loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._ws_main(context))
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _ws_main(self, context: LocalSpeechContext):
        config = cast(LocalSpeechConfig, context.config)
        timeout = aiohttp.ClientTimeout(total=None, connect=config.connect_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            logger.info("LocalSpeechService connecting websocket: {}", config.ws_url)
            async with session.ws_connect(config.ws_url) as ws:
                init_payload = {
                    "chunk_size": config.chunk_size,
                    "mode": config.mode,
                    "is_speaking": True,
                    "wav_format": config.wav_format,
                    "wav_name": config.wav_name,
                    "itn": config.itn,
                    "user_id": config.user_id,
                    "session_id": context.session_id,
                    "llm_url": config.llm_url,
                }
                logger.info("LocalSpeechService send init payload: {}", init_payload)
                await ws.send_json(init_payload)
                context.command_queue = asyncio.Queue()
                context.ready_event.set()
                sender = asyncio.create_task(self._sender(context, ws))
                receiver = asyncio.create_task(self._receiver(context, ws))
                done, pending = await asyncio.wait(
                    [sender, receiver],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    exc = task.exception()
                    if exc is not None and not context.stop_event.is_set():
                        logger.opt(exception=exc).error("Local speech websocket loop stopped unexpectedly")

    async def _sender(self, context: LocalSpeechContext, ws: aiohttp.ClientWebSocketResponse):
        while not context.stop_event.is_set():
            command = await context.command_queue.get()
            kind = command.get("kind")
            if kind == "close":
                await ws.close()
                return
            if kind == "audio":
                await ws.send_bytes(command["data"])
            elif kind == "json":
                logger.info("LocalSpeechService send json payload: {}", command["data"])
                await ws.send_json(command["data"])
            elif kind == "text":
                payload = command["data"]
                logger.info("LocalSpeechService send text payload via websocket: {}", payload)
                if isinstance(payload, str):
                    await ws.send_str(payload)
                else:
                    await ws.send_json(payload)

    async def _receiver(self, context: LocalSpeechContext, ws: aiohttp.ClientWebSocketResponse):
        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                self._handle_binary_audio_chunk(context, message.data)
                continue

            if message.type != aiohttp.WSMsgType.TEXT:
                logger.info("LocalSpeechService received websocket frame type: {}", message.type)
                continue

            try:
                payload = json.loads(message.data)
            except json.JSONDecodeError:
                logger.info("LocalSpeechService received non-json text message: {}", message.data)
                continue

            logger.info("LocalSpeechService received json payload: {}", payload)

            if isinstance(payload, dict) and "message" in payload and "session_id" in payload:
                self._submit_avatar_text(context, payload["message"], is_end=False)
                if context.current_turn_mode == "text":
                    logger.info(
                        "LocalSpeechService completing text-only turn without waiting for is_final: "
                        "session_id={}, speech_id={}",
                        context.session_id,
                        context.active_speech_id or context.session_id,
                    )
                    self._submit_end_markers(context)
                continue

            if isinstance(payload, dict) and payload.get("type") == "text" and isinstance(payload.get("data"), str):
                self._submit_avatar_text(context, payload["data"], is_end=False)
                if context.current_turn_mode == "text" and payload.get("is_final"):
                    logger.info(
                        "LocalSpeechService completing text turn on final text payload: "
                        "session_id={}, speech_id={}",
                        context.session_id,
                        context.active_speech_id or context.session_id,
                    )
                    self._submit_end_markers(context)
                continue

            if isinstance(payload, dict) and payload.get("type") in {"asr", "transcript", "human_text"} and \
                    isinstance(payload.get("data"), str):
                self._submit_human_text(context, payload["data"], is_end=bool(payload.get("is_final")))
                continue

            if isinstance(payload, dict) and "is_final" in payload:
                if payload.get("is_final"):
                    self._flush_buffered_audio(context)
                    self._submit_end_markers(context)

    def _enqueue_command(self, context: LocalSpeechContext, command: dict):
        future = asyncio.run_coroutine_threadsafe(context.command_queue.put(command), context.loop)
        future.result(timeout=2)

    def _handle_binary_audio_chunk(self, context: LocalSpeechContext, audio_bytes: bytes):
        if not audio_bytes:
            return

        context.received_audio_chunk_count += 1
        context.received_audio_byte_count += len(audio_bytes)

        if context.audio_transport_mode is None:
            if self._looks_like_wav_header(audio_bytes):
                context.audio_transport_mode = "wav_container"
                logger.info(
                    "LocalSpeechService detected WAV container stream; buffering until is_final. "
                    "session_id={}, speech_id={}",
                    context.session_id,
                    context.active_speech_id or context.session_id,
                )
            else:
                context.audio_transport_mode = "pcm_frames"

        if context.audio_transport_mode == "wav_container":
            context.audio_container_buffer.extend(audio_bytes)
            return

        if context.received_audio_chunk_count == 1:
            logger.info(
                "LocalSpeechService detected PCM frame stream; session_id={}, speech_id={}",
                context.session_id,
                context.active_speech_id or context.session_id,
            )
        self._submit_audio_chunk(context, audio_bytes)

    def _flush_buffered_audio(self, context: LocalSpeechContext):
        if context.audio_transport_mode != "wav_container":
            return
        if not context.audio_container_buffer:
            return

        logger.info(
            "LocalSpeechService decode buffered WAV audio: session_id={}, speech_id={}, bytes={}, chunks={}",
            context.session_id,
            context.active_speech_id or context.session_id,
            len(context.audio_container_buffer),
            context.received_audio_chunk_count,
        )
        self._submit_audio_chunk(context, bytes(context.audio_container_buffer))
        context.audio_container_buffer.clear()

    def _submit_avatar_text(self, context: LocalSpeechContext, text: str, is_end: bool):
        if text is None:
            text = ""
        logger.info("LocalSpeechService submit avatar text: session_id={}, speech_id={}, is_end={}, text={}",
                    context.session_id, context.active_speech_id or context.session_id, is_end, text)
        detail = self.get_handler_detail(None, context)
        definition = detail.outputs[ChatDataType.AVATAR_TEXT].definition
        bundle = DataBundle(definition)
        bundle.set_main_data(text)
        bundle.add_meta("avatar_text_end", is_end)
        bundle.add_meta("speech_id", context.active_speech_id or context.session_id)
        context.submit_data(ChatData(type=ChatDataType.AVATAR_TEXT, data=bundle))

    def _submit_human_text(self, context: LocalSpeechContext, text: str, is_end: bool):
        if text is None:
            text = ""
        logger.info("LocalSpeechService submit human text: session_id={}, speech_id={}, is_end={}, text={}",
                    context.session_id, context.active_speech_id or context.session_id, is_end, text)
        detail = self.get_handler_detail(None, context)
        definition = detail.outputs[ChatDataType.HUMAN_TEXT].definition
        bundle = DataBundle(definition)
        bundle.set_main_data(text)
        bundle.add_meta("human_text_end", is_end)
        bundle.add_meta("speech_id", context.active_speech_id or context.session_id)
        context.submit_data(ChatData(type=ChatDataType.HUMAN_TEXT, data=bundle))

    def _submit_audio_chunk(self, context: LocalSpeechContext, audio_bytes: bytes):
        audio_np, orig_sr = self._decode_audio_bytes(audio_bytes, context.config.sample_rate)
        if audio_np is None or audio_np.size == 0:
            return
        if orig_sr != context.config.sample_rate:
            audio_np = librosa.resample(audio_np, orig_sr=orig_sr, target_sr=context.config.sample_rate)
        self._dump_debug_audio(
            context,
            audio_np,
            context.config.sample_rate,
            suffix="decoded_before_trim",
        )
        original_samples = int(audio_np.shape[0])
        trim_info = {"trim_start_ms": 0, "trim_end_ms": 0}
        self._dump_debug_audio(
            context,
            audio_np,
            context.config.sample_rate,
            suffix="submitted_to_avatar",
        )
        logger.info(
            "LocalSpeechService submit avatar audio: session_id={}, speech_id={}, samples={}, "
            "original_samples={}, sr={}, chunks={}, bytes={}, trim_start_ms={}, trim_end_ms={}",
            context.session_id,
            context.active_speech_id or context.session_id,
            int(audio_np.shape[0]),
            original_samples,
            context.config.sample_rate,
            context.received_audio_chunk_count,
            context.received_audio_byte_count,
            trim_info["trim_start_ms"],
            trim_info["trim_end_ms"],
        )
        context.received_audio_for_turn = True
        detail = self.get_handler_detail(None, context)
        definition = detail.outputs[ChatDataType.AVATAR_AUDIO].definition
        bundle = DataBundle(definition)
        bundle.set_main_data(audio_np[np.newaxis, ...])
        bundle.add_meta("avatar_speech_end", False)
        bundle.add_meta("speech_id", context.active_speech_id or context.session_id)
        context.submit_data(ChatData(type=ChatDataType.AVATAR_AUDIO, data=bundle))

    def _submit_end_markers(self, context: LocalSpeechContext):
        current_speech_id = context.active_speech_id or context.session_id
        if context.completed_speech_id == current_speech_id:
            logger.info(
                "LocalSpeechService skip duplicate end markers: session_id={}, speech_id={}",
                context.session_id,
                current_speech_id,
            )
            return
        logger.info("LocalSpeechService submit end markers: session_id={}, speech_id={}",
                    context.session_id, current_speech_id)
        if not context.received_audio_for_turn:
            logger.warning(
                "LocalSpeechService did not receive any audio chunks for this turn. "
                "The websocket backend likely returned text only, so the avatar will stay silent. "
                "session_id={}, speech_id={}",
                context.session_id,
                current_speech_id,
            )
        detail = self.get_handler_detail(None, context)

        audio_definition = detail.outputs[ChatDataType.AVATAR_AUDIO].definition
        audio_bundle = DataBundle(audio_definition)
        audio_bundle.set_main_data(np.zeros((1, 240), dtype=np.float32))
        audio_bundle.add_meta("avatar_speech_end", True)
        audio_bundle.add_meta("speech_id", current_speech_id)
        context.submit_data(ChatData(type=ChatDataType.AVATAR_AUDIO, data=audio_bundle))

        if context.pending_text_end:
            self._submit_avatar_text(context, "", is_end=True)
            context.pending_text_end = False
        if context.shared_states is not None and context.current_turn_mode == "text":
            context.shared_states.enable_vad = True
        context.completed_speech_id = current_speech_id
        context.current_turn_mode = None
        context.received_audio_for_turn = False
        context.audio_transport_mode = None
        context.audio_container_buffer.clear()
        context.received_audio_chunk_count = 0
        context.received_audio_byte_count = 0

    @staticmethod
    def _float_audio_to_pcm16_bytes(audio: np.ndarray) -> bytes:
        audio = np.asarray(audio).squeeze()
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        return (audio * 32767.0).astype(np.int16).tobytes()

    @staticmethod
    def _format_text_payload(context: LocalSpeechContext, text: str):
        config = cast(LocalSpeechConfig, context.config)
        payload = {
            "message": text,
            "session_id": context.session_id,
        }
        if config.llm_url:
            payload["llm_url"] = config.llm_url
        return payload

    @staticmethod
    def _decode_audio_bytes(audio_bytes: bytes, fallback_sample_rate: int):
        wav_result = HandlerLocalSpeech._decode_wav_pcm_bytes(audio_bytes)
        if wav_result is not None:
            audio_np, sr = wav_result
            logger.info(
                "Decoded audio as WAV container: samples={}, sample_rate={}",
                audio_np.shape[0],
                sr,
            )
            return audio_np, sr

        try:
            audio_np, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
            if audio_np is not None and len(audio_np) > 0:
                if getattr(audio_np, "ndim", 1) > 1:
                    audio_np = audio_np[:, 0]
                return np.asarray(audio_np, dtype=np.float32), sr
        except Exception:
            pass

        try:
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            if audio_np.size > 0:
                return audio_np, fallback_sample_rate
        except Exception:
            pass

        logger.warning("Failed to decode local speech audio chunk, bytes={}", len(audio_bytes))
        return None, fallback_sample_rate

    @staticmethod
    def _dump_debug_audio(context: LocalSpeechContext, audio_np: np.ndarray, sample_rate: int, suffix: str):
        if not context.config.enable_debug_audio_dump:
            return
        if audio_np is None or audio_np.size == 0:
            return

        try:
            speech_id = context.active_speech_id or context.session_id
            safe_speech_id = speech_id.replace("/", "_").replace("\\", "_")
            debug_dir = Path(context.config.debug_audio_dir)
            debug_dir.mkdir(parents=True, exist_ok=True)
            filepath = debug_dir / f"{safe_speech_id}_{suffix}.wav"
            sf.write(str(filepath), np.asarray(audio_np, dtype=np.float32), sample_rate, subtype="PCM_16")
            logger.info(
                "LocalSpeechService saved debug audio: session_id={}, speech_id={}, path={}, samples={}, sr={}",
                context.session_id,
                speech_id,
                filepath,
                int(audio_np.shape[0]),
                sample_rate,
            )
        except Exception as exc:
            logger.warning("LocalSpeechService failed to save debug audio {}: {}", suffix, exc)

    @staticmethod
    def _looks_like_wav_header(audio_bytes: bytes) -> bool:
        return len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"

    @staticmethod
    def _decode_wav_pcm_bytes(audio_bytes: bytes):
        if not HandlerLocalSpeech._looks_like_wav_header(audio_bytes):
            return None
        if len(audio_bytes) < 44:
            return None

        try:
            offset = 12
            fmt_chunk = None
            data_offset = None
            data_size = None

            while offset + 8 <= len(audio_bytes):
                chunk_id = audio_bytes[offset: offset + 4]
                chunk_size = struct.unpack_from("<I", audio_bytes, offset + 4)[0]
                chunk_data_offset = offset + 8
                next_offset = chunk_data_offset + chunk_size + (chunk_size % 2)

                if chunk_id == b"fmt " and chunk_size >= 16 and chunk_data_offset + 16 <= len(audio_bytes):
                    fmt_chunk = struct.unpack_from("<HHIIHH", audio_bytes, chunk_data_offset)
                elif chunk_id == b"data":
                    data_offset = chunk_data_offset
                    data_size = chunk_size
                    break

                if next_offset <= offset:
                    break
                offset = next_offset

            if fmt_chunk is None or data_offset is None:
                return None

            audio_format, channels, sample_rate, _byte_rate, block_align, bits_per_sample = fmt_chunk
            if audio_format != 1 or bits_per_sample != 16:
                logger.warning(
                    "Unsupported WAV format: audio_format={}, bits_per_sample={}",
                    audio_format,
                    bits_per_sample,
                )
                return None

            if block_align <= 0:
                block_align = channels * 2
            if block_align <= 0:
                return None

            available_bytes = len(audio_bytes) - data_offset
            if data_size is None or data_size == 0 or data_size > available_bytes:
                logger.warning(
                    "WAV header has invalid data size {}, using remaining payload bytes {} instead",
                    data_size,
                    available_bytes,
                )
                data_size = available_bytes

            data_size -= data_size % block_align
            if data_size <= 0:
                return None

            pcm_bytes = audio_bytes[data_offset: data_offset + data_size]
            audio_np = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0

            if channels > 1:
                audio_np = audio_np.reshape(-1, channels)[:, 0]

            return audio_np, sample_rate
        except Exception as exc:
            logger.warning("Failed to parse WAV payload manually: {}", exc)
            return None
