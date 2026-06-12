import asyncio
import edge_tts
import ctypes
import os

def play_mp3_windows(file_path):
    print("Playing:", file_path)
    mci = ctypes.windll.winmm.mciSendStringW
    # open file
    res_open = mci(f'open "{file_path}" type mpegvideo alias myaudio', None, 0, None)
    if res_open != 0:
        print("Failed to open:", res_open)
    
    # play file
    res_play = mci('play myaudio wait', None, 0, None)
    if res_play != 0:
        print("Failed to play:", res_play)
        
    # close file
    mci('close myaudio', None, 0, None)

async def test():
    communicate = edge_tts.Communicate("Hello, this is a test using native windows audio.", "en-US-AriaNeural")
    audio_data = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_data += chunk["data"]
            
    tmp = "test.mp3"
    with open(tmp, "wb") as f:
        f.write(audio_data)
        
    play_mp3_windows(tmp)
    os.remove(tmp)
    print("Test complete.")

if __name__ == "__main__":
    asyncio.run(test())
