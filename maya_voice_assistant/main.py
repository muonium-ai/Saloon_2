import asyncio
import os
import io
import sys
import ctypes
import uuid
import json
import threading
import http.server
import socketserver
import websockets
import numpy as np
from typing import AsyncGenerator

from dotenv import load_dotenv
import edge_tts

from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.services.tts_service import TTSService
from pipecat.frames.frames import (
    Frame, TTSStartedFrame, TTSStoppedFrame, ErrorFrame, AudioRawFrame,
    TranscriptionFrame, InterimTranscriptionFrame, TextFrame
)
from pipecat.services.deepgram.stt import DeepgramSTTService, LiveOptions
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair

# Import the local microphone transport
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

# Load environment variables
load_dotenv()

# Verify API Keys
if not os.getenv("DEEPGRAM_API_KEY") or not os.getenv("OPENROUTER_API_KEY"):
    print("ERROR: Missing API Keys. Please copy .env.example to .env and add your keys.")
    sys.exit(1)

# Serve the HTML frontend quietly
def serve_html():
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args): pass
    with socketserver.TCPServer(("", 8080), QuietHandler) as httpd:
        httpd.serve_forever()

threading.Thread(target=serve_html, daemon=True).start()

class FrontendManager:
    def __init__(self):
        self.connected_clients = set()
        self.status = "listening"

    async def broadcast_volume(self, rms):
        if self.status == "speaking": return
        await self._broadcast({"type": "volume", "value": rms})

    async def broadcast_status(self, status):
        self.status = status
        await self._broadcast({"type": "status", "status": status})

    async def broadcast_user_text(self, text, is_final=False):
        await self._broadcast({"type": "user_text", "text": text, "is_final": is_final})

    async def broadcast_ai_text(self, text):
        await self._broadcast({"type": "ai_text", "text": text})

    async def _broadcast(self, data):
        if not self.connected_clients: return
        msg = json.dumps(data)
        for client in list(self.connected_clients):
            try:
                await client.send(msg)
            except Exception:
                self.connected_clients.remove(client)

class VolumeProcessor(FrameProcessor):
    def __init__(self, frontend):
        super().__init__()
        self.frontend = frontend
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, AudioRawFrame):
            audio_array = np.frombuffer(frame.audio, dtype=np.int16)
            if len(audio_array) > 0:
                rms = int(np.sqrt(np.mean(np.square(audio_array, dtype=np.float32))))
                await self.frontend.broadcast_volume(rms)

class StatusProcessor(FrameProcessor):
    def __init__(self, frontend):
        super().__init__()
        self.frontend = frontend
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSStartedFrame):
            await self.frontend.broadcast_status("speaking")
        elif isinstance(frame, TTSStoppedFrame):
            await self.frontend.broadcast_status("listening")

class UserTranscriptionProcessor(FrameProcessor):
    def __init__(self, frontend):
        super().__init__()
        self.frontend = frontend
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame):
            await self.frontend.broadcast_user_text(frame.text, is_final=False)
        elif isinstance(frame, TranscriptionFrame):
            await self.frontend.broadcast_user_text(frame.text, is_final=True)

class AITranscriptionProcessor(FrameProcessor):
    def __init__(self, frontend):
        super().__init__()
        self.frontend = frontend
        self.current_text = ""
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self.current_text = "" # Reset on new user turn
        elif isinstance(frame, TextFrame) and direction == FrameDirection.DOWNSTREAM:
            self.current_text += frame.text
            await self.frontend.broadcast_ai_text(self.current_text)

class EdgeTTSService(TTSService):
    """Custom Pipecat TTS Service using free Edge-TTS and Pygame for playback."""
    
    def __init__(self, voice="en-US-AriaNeural"):
        super().__init__()
        self._voice = voice

    async def run_tts(self, text: str) -> AsyncGenerator[Frame, None]:
        yield TTSStartedFrame()
        try:
            print(f"\n[Maya]: {text}")
            
            # Generate speech audio using edge-tts
            communicate = edge_tts.Communicate(text, self._voice)
            audio_data = b""
            
            # Stream the generated MP3 bytes into memory
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            
            if audio_data:
                # Play audio in a separate thread so we don't block the async Pipecat loop
                await asyncio.to_thread(self._play_audio, audio_data)
                
        except Exception as e:
            print(f"EdgeTTS Error: {e}")
            yield ErrorFrame(str(e))
            
        yield TTSStoppedFrame()

    def _play_audio(self, audio_data):
        """Plays the MP3 audio bytes seamlessly using native Windows audio."""
        # Create a unique temporary file for each utterance
        tmp_file = f"temp_maya_{uuid.uuid4().hex}.mp3"
        with open(tmp_file, "wb") as f:
            f.write(audio_data)
            
        try:
            mci = ctypes.windll.winmm.mciSendStringW
            alias = f"audio_{uuid.uuid4().hex}"
            
            # Open the mp3 file
            mci(f'open "{tmp_file}" type mpegvideo alias {alias}', None, 0, None)
            
            # Play and wait until it finishes
            mci(f'play {alias} wait', None, 0, None)
            
            # Close the file handle
            mci(f'close {alias}', None, 0, None)
        finally:
            # Clean up the temporary file
            try:
                os.remove(tmp_file)
            except Exception as e:
                print(f"Warning: Could not remove temp audio file {tmp_file}: {e}")

async def main():
    print("Starting Maya AI System...")

    frontend = FrontendManager()

    async def ws_handler(websocket):
        frontend.connected_clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            frontend.connected_clients.remove(websocket)

    # Start WebSocket server
    await websockets.serve(ws_handler, "localhost", 8000)

    # 1. Transport: Microphone Input
    # This automatically connects to your default Windows microphone
    transport = LocalAudioTransport(LocalAudioTransportParams(audio_out_enabled=False))

    # 2. STT: Deepgram Nova-3
    stt = DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        live_options=LiveOptions(model="nova-3", language="en-US", smart_format=True)
    )

    # 3. LLM: OpenRouter (Qwen 80B)
    llm = OpenAILLMService(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        model=os.getenv("OPENROUTER_MODEL", "qwen/qwen3-80b:free")
    )

    # 4. TTS: Edge-TTS
    # Aria is a highly natural, warm female voice included in edge-tts
    tts = EdgeTTSService(voice="en-US-AriaNeural")

    # 5. Context Manager (Memory & System Prompt)
    messages = [
        {
            "role": "system",
            "content": "You are Maya, a warm, elegant, premium human receptionist. Speak naturally, short and helpful. Never sound robotic."
        }
    ]
    context = LLMContext(messages)
    context_aggregator = LLMContextAggregatorPair(context)

    # Build the Conversational Pipeline
    pipeline = Pipeline([
        transport.input(),             # Read from Microphone
        VolumeProcessor(frontend),     # Capture mic volume
        stt,                           # Transcribe Speech to Text
        UserTranscriptionProcessor(frontend), # Broadcast User Text
        context_aggregator.user(),     # Add user's text to conversation history
        llm,                           # Generate AI Response
        AITranscriptionProcessor(frontend),   # Broadcast AI Text
        context_aggregator.assistant(),# Add AI's text to conversation history
        tts,                           # Speak the AI's Response aloud
        StatusProcessor(frontend)      # Capture speaking status
    ])

    # Run the pipeline allowing natural conversational interruptions
    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))
    runner = PipelineRunner()

    print("\n" + "="*50)
    print("🎤 MAYA IS READY! Start speaking into your microphone.")
    print("="*50 + "\n")

    await runner.run(task)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting Maya AI...")
