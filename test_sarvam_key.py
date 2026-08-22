import os
import sys
import wave
import struct
import httpx
import asyncio

sys.stdout.reconfigure(encoding='utf-8')

def generate_sample_wav():
    wav_path = "sample_test.wav"
    sample_rate = 16000
    duration = 1.0
    num_samples = int(sample_rate * duration)
    
    with wave.open(wav_path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        data = struct.pack('<' + ('h' * num_samples), *([0] * num_samples))
        wf.writeframes(data)
    return wav_path

async def test_sarvam():
    api_key = ""
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#") and "=" in line:
                    k, v = line.strip().split("=", 1)
                    if k.strip() == "SARVAM_API_KEY":
                        api_key = v.strip().strip('"\'')

    print(f"Testing Sarvam API Key: '{api_key[:12]}...'")
    
    wav_path = generate_sample_wav()
    with open(wav_path, "rb") as f:
        file_bytes = f.read()

    url = "https://api.sarvam.ai/speech-to-text"
    headers = {
        "api-subscription-key": api_key
    }
    files = {
        "file": ("sample_test.wav", file_bytes, "audio/wav")
    }
    data = {
        "model": "saarika:v2.5",
        "language_code": "hi-IN"
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers=headers, data=data, files=files)
            print(f"Status Code: {resp.status_code}")
            print(f"Response: {resp.text}")

            if resp.status_code == 200:
                print("\n✅ SUCCESS! SARVAM STT API IS WORKING PERFECTLY!")
            else:
                print(f"\n❌ Error ({resp.status_code}): {resp.text}")

    except Exception as e:
        print(f"Connection error: {e}")
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)

if __name__ == "__main__":
    asyncio.run(test_sarvam())
