
import wave
import struct

from dataclasses import Field, dataclass, field
import logging
from torch.multiprocessing import Process, Queue
import torch.multiprocessing as mp

import io
import os
import sys

import librosa
from loguru import logger
import numpy as np
import requests
import soundfile as sf

from engine_utils.directory_info import DirectoryInfo


# @dataclass
# class TTSConfig:
#     model: any = None
#     model_name: str = field(default=None)
#     api_url: str = field(default=None)
#     spk_id: str = field(default=None)
#     ref_audio_text: str = field(default=None)
#     ref_audio_buffer: np.ndarray = None
#     sample_rate: int = field(default=24000)
spawn_context = mp.get_context('spawn')   

class TTSCosyVoiceProcessor(spawn_context.Process):
    def __init__(self, handler_root: str, config: any, input_queue: Queue, output_queue: Queue):
        super().__init__()
        self.handler_root = handler_root
        self.model = None
        self.model_name = config.model_name
        self.api_url = config.api_url
        self.spk_id = config.spk_id
        self.ref_audio_text = config.ref_audio_text
        self.ref_audio_path = config.ref_audio_path
        self.ref_audio_buffer = None
        self.sample_rate = config.sample_rate
        self.api_key = config.api_key
        # Extra parameters for remote API
        self.text_lang = getattr(config, 'text_lang', 'zh')
        self.prompt_lang = getattr(config, 'prompt_lang', 'zh')
        self.text_split_method = getattr(config, 'text_split_method', 'cut5')
        self.batch_size = getattr(config, 'batch_size', 20)
        self.media_type = getattr(config, 'media_type', 'wav')
        self.streaming_mode = getattr(config, 'streaming_mode', True)

        self.input_queue = input_queue
        self.output_queue = output_queue
        self.dump_audio = False

    @staticmethod
    def _decode_wav_from_bytes(wav_bytes: bytes):
        tts_speech = None
        orig_sr = None

        try:
            tts_speech, orig_sr = sf.read(io.BytesIO(wav_bytes), dtype='float32', always_2d=False)
            if tts_speech is not None and len(tts_speech) > 0:
                return tts_speech, orig_sr
        except Exception:
            pass

        try:
            with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
                orig_sr = wf.getframerate()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                n_frames = wf.getnframes()
                raw_audio = wf.readframes(n_frames)

            if raw_audio:
                if sampwidth == 2:
                    tts_speech = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0
                elif sampwidth == 4:
                    tts_speech = np.frombuffer(raw_audio, dtype=np.int32).astype(np.float32) / 2147483648.0
                else:
                    raise ValueError(f"Unsupported wav sample width: {sampwidth}")

                if n_channels > 1:
                    tts_speech = tts_speech.reshape(-1, n_channels)[:, 0]

                if len(tts_speech) > 0:
                    return tts_speech, orig_sr
        except Exception:
            pass

        try:
            if wav_bytes[0:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
                raise ValueError("Not a RIFF/WAVE file")

            offset = 12
            audio_format = None
            n_channels = None
            sample_rate = None
            bits_per_sample = None
            data_chunk = None

            chunk_summary = []
            while offset + 8 <= len(wav_bytes):
                chunk_id = wav_bytes[offset:offset + 4]
                chunk_size = struct.unpack("<I", wav_bytes[offset + 4:offset + 8])[0]
                chunk_start = offset + 8
                chunk_end = chunk_start + chunk_size
                chunk_summary.append((chunk_id.decode("ascii", errors="replace"), chunk_size, chunk_start, chunk_end))

                if chunk_end > len(wav_bytes):
                    chunk_end = len(wav_bytes)

                if chunk_id == b"fmt " and chunk_end - chunk_start >= 16:
                    fmt = wav_bytes[chunk_start:chunk_start + 16]
                    audio_format, n_channels, sample_rate, _, _, bits_per_sample = struct.unpack("<HHIIHH", fmt)
                elif chunk_id == b"data":
                    # Some remote services appear to emit a valid playable wav whose
                    # data chunk size is incorrectly written as 0. In that case, fall
                    # back to the remaining payload bytes.
                    if chunk_size == 0 and chunk_start < len(wav_bytes):
                        logger.warning(
                            "WAV data chunk size is 0 but file has trailing payload; salvaging {} trailing bytes as PCM data",
                            len(wav_bytes) - chunk_start,
                        )
                        data_chunk = wav_bytes[chunk_start:]
                    else:
                        data_chunk = wav_bytes[chunk_start:chunk_end]
                    break

                offset = chunk_start + chunk_size + (chunk_size % 2)

            if audio_format != 1:
                raise ValueError(f"Unsupported wav audio format: {audio_format}")
            if data_chunk is None or n_channels is None or sample_rate is None or bits_per_sample is None:
                raise ValueError("Missing fmt/data chunk in wav response")

            if bits_per_sample == 16:
                tts_speech = np.frombuffer(data_chunk, dtype=np.int16).astype(np.float32) / 32768.0
            elif bits_per_sample == 32:
                tts_speech = np.frombuffer(data_chunk, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported bits_per_sample: {bits_per_sample}")

            if n_channels > 1:
                tts_speech = tts_speech.reshape(-1, n_channels)[:, 0]

            if len(tts_speech) == 0:
                raise ValueError(f"Decoded empty audio from chunks: {chunk_summary}")

            return tts_speech, sample_rate
        except Exception as e:
            raise ValueError(f"Failed to decode wav bytes: {e}") from e

    def run(self):
        logger.remove()
        logger.add(sys.stdout, level='INFO')
        if self.dump_audio:
            dump_file_path = os.path.join(DirectoryInfo.get_project_dir(),
                                            "dump_avatar_audio.pcm")
            self.audio_dump_file = open(dump_file_path, "wb")
        logger.info('start tts processor')
        # use local model
        if self.api_key is None and self.model_name is not None:
            sys.path.append(os.path.join(self.handler_root, "CosyVoice"))
            sys.path.append(os.path.join(self.handler_root, 'CosyVoice', 'third_party', 'Matcha-TTS'))
            from handlers.tts.cosyvoice.CosyVoice.cosyvoice.utils.file_utils import load_wav
            from handlers.tts.cosyvoice.CosyVoice.cosyvoice.cli.cosyvoice import CosyVoice, CosyVoice2
            try:
                self.model = CosyVoice(model_dir=self.model_name)
            except Exception:
                try:
                    self.model = CosyVoice2(model_dir=self.model_name)
                except Exception:
                    raise TypeError('no valid model_type!')
            self.model.sample_rate = self.sample_rate
            if self.ref_audio_path:
                self.ref_audio_buffer = load_wav(self.ref_audio_path, self.sample_rate)
                self.ref_audio_text = self.ref_audio_text
            init_text = '欢迎来到中国2025'
            response = None
            if self.ref_audio_buffer is not None:
                response = self.model.inference_zero_shot(
                    init_text, self.ref_audio_text, self.ref_audio_buffer, True)
            elif self.spk_id:
                response = self.model.inference_sft(init_text, self.spk_id)
            else:
                logger.error('cosyvoice need a ref_audio or spk_id')
                return
            if response is not None:
                for tts_speech in response:
                    self.output_queue.put({
                        'key': '',
                        'tts_speech': tts_speech,
                        'session_id': ''
                    })
                    logger.debug('tts test')
        elif self.api_key is not None:
            raise TypeError('api_key not support yet')
        # For remote API (model is None but api_url set), we are ready immediately
        if self.model is None and self.api_url is not None:
            logger.info('remote TTS processor ready')
            # Send an empty response to signal ready to main process
            self.output_queue.put({
                'key': '',
                'tts_speech': np.zeros((1, 0)),
                'session_id': ''
            })
        logger.info('tts processor started')
        while True:
            try:
                logger.debug('wait for tts task in')
                input = self.input_queue.get(timeout=5)
                logger.debug(f'get tts task in {input}')
            except Exception:
                continue
            input_text = input['text']
            key = input['key']
            session_id = input['session_id']
            if (len(input_text) < 1):
                # ignore
                logger.info('ignore empty input_text')
            elif self.model is None and self.api_url is not None:
                # Match the deployed remote API:
                # /tts?text=...&text_lang=zh&ref_audio_path=...&prompt_lang=zh
                #      &prompt_text=...&text_split_method=cut5&batch_size=20
                #      &media_type=wav&streaming_mode=true
                params = {
                    'text': input_text,
                    'text_lang': self.text_lang,
                    'ref_audio_path': self.ref_audio_path,
                    'prompt_lang': self.prompt_lang,
                    'prompt_text': self.ref_audio_text,
                    'text_split_method': self.text_split_method,
                    'batch_size': self.batch_size,
                    'media_type': self.media_type,
                    'streaming_mode': str(self.streaming_mode).lower(),
                }
                params = {k: v for k, v in params.items() if v is not None}
                logger.info(f"CosyVoice remote request params: {params}")

                try:
                    response = requests.get(self.api_url, params=params, timeout=(5, 20))
                except requests.exceptions.Timeout as e:
                    logger.opt(exception=e).warning(
                        "CosyVoice remote request timed out after connect/read timeout for text length={}",
                        len(input_text),
                    )
                    continue
                except requests.exceptions.RequestException as e:
                    logger.opt(exception=e).error("CosyVoice remote request failed")
                    continue
                # logger.info(
                #     f"CosyVoice remote response status={response.status_code}, "
                #     f"content_type={response.headers.get('content-type')}, "
                #     f"content_length={len(response.content)}"
                # )

                # debug_path = os.path.join(DirectoryInfo.get_project_dir(), "debug_remote_tts.wav")
                # with open(debug_path, "wb") as f:
                #     f.write(response.content)
                # logger.info(f"Saved remote TTS response to {debug_path}")

                if response.status_code != 200:
                    logger.info(f"Request failed with status code {response.status_code}")
                    continue
                logger.info(
                    "CosyVoice remote response status={}, content_type={}, content_length={}",
                    response.status_code,
                    response.headers.get('content-type'),
                    len(response.content),
                )

                debug_path = os.path.join(DirectoryInfo.get_project_dir(), "debug_remote_tts.wav")
                with open(debug_path, "wb") as f:
                    f.write(response.content)
                logger.info(f"Saved remote TTS response to {debug_path}")

                try:
                    tts_speech, orig_sr = self._decode_wav_from_bytes(response.content)
                except Exception as e:
                    logger.opt(exception=e).error("Failed to decode remote TTS wav response")
                    continue

                if tts_speech is None or len(tts_speech) == 0:
                    logger.warning(
                        "Remote TTS returned empty audio: sample_rate={}, dtype={}, shape={}",
                        orig_sr,
                        getattr(tts_speech, "dtype", None),
                        getattr(tts_speech, "shape", None),
                    )
                    continue

                if tts_speech.ndim > 1:
                    tts_speech = tts_speech[:, 0]

                if orig_sr != self.sample_rate:
                    output_audio = librosa.resample(tts_speech, orig_sr=orig_sr, target_sr=self.sample_rate)
                else:
                    output_audio = tts_speech

                out_audio = output_audio[np.newaxis, ...]
                output = {
                    'key': key,
                    'tts_speech': out_audio,
                    'session_id': session_id
                }
                self.output_queue.put(output)
            # if self.api_key is not None:
            #     self.model.streaming_call(input_text)

            #     for tts_audio in self.callback_instance.get_data_generator():
            #         tts_speech = np.array(np.frombuffer(tts_audio, dtype=np.int16)).astype(np.float32)/32767
            #         logger.info('audio response', tts_speech.shape)

            #         output_audio = librosa.resample(tts_speech, orig_sr=self.sample_rate, target_sr=24000)
            #         out_audio = output_audio[np.newaxis, ...]
            #         yield out_audio
            else:
                response = None
                if self.model:
                    if self.ref_audio_buffer is not None:
                        response = self.model.inference_zero_shot(
                            input_text, self.ref_audio_text, self.ref_audio_buffer, True)
                    elif self.spk_id:
                        response = self.model.inference_sft(input_text, self.spk_id, True)
                    else:
                        logger.error('cosyvoice need a ref_audio or spk_id')
                        return

                for tts_speech in response:
                    tts_audio = tts_speech['tts_speech'].numpy()
                    logger.debug(f'tts sample rate {self.model.sample_rate}')
                    tts_audio = tts_audio  # librosa.resample(tts_audio, orig_sr=self.model.sample_rate, target_sr=24000)
                    # tts_audio = torchaudio.transforms.Resample(orig_freq=22050, new_freq=24000)(tts_audio)
                    if self.dump_audio:
                        dump_audio = tts_audio
                        self.audio_dump_file.write(dump_audio.tobytes())
                    output = {
                        'key': key,
                        'tts_speech': tts_audio,
                        'session_id': session_id
                    }
                    self.output_queue.put(output)
            output = {
                'key': key,
                'tts_speech': None,
                'session_id': session_id
            }
            self.output_queue.put(output)
