import os
import httpx
import logging

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"

async def transcribe_audio(file_bytes: bytes, filename: str = "audio.wav", language_code: str = "unknown") -> str:
    """Transcribes audio using Sarvam Speech-to-Text API."""
    api_key = os.getenv("SARVAM_API_KEY", "").strip('"\'')
    if not api_key:
        raise ValueError("SARVAM_API_KEY is not set in environment variables. Please configure SARVAM_API_KEY in .env")
    
    headers = {
        "api-subscription-key": api_key
    }
    
    files = {
        "file": (filename, file_bytes, "audio/wav")
    }
    
    # Supported Sarvam models: 'saarika:v2.5', 'saaras:v3', 'saarika:v1', 'saarika:flash'
    data = {
        "model": "saarika:v2.5",
        "language_code": language_code if language_code != "unknown" else "hi-IN",
        "with_timestamps": "false"
    }
    
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.post(SARVAM_STT_URL, headers=headers, data=data, files=files)
        if response.status_code != 200:
            logging.error(f"Sarvam STT failed ({response.status_code}): {response.text}")
            raise RuntimeError(f"Sarvam STT API Error ({response.status_code}): {response.text}")
            
        res_json = response.json()
        transcript = res_json.get("transcript", "")
        return transcript
