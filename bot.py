# bot.py
import os
import tempfile
import asyncio
import aiohttp

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from aiogram.filters import CommandStart, Command
from aiogram.enums import ParseMode, ChatAction
from aiogram.client.default import DefaultBotProperties

# === ASR: SpeechRecognition + pydub ===
import speech_recognition as sr
from pydub import AudioSegment


# ---------------------------
# Configuration
# ---------------------------
BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]  # set in env
SERVER_URL = os.environ.get("SERVER_URL", "http://localhost:8000")
ASR_LANGUAGE = os.environ.get("ASR_LANGUAGE", "en-US")  # Google SR language

bot = Bot(BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
dp = Dispatcher()

# Explanations for labels (adjust to your case)

EXPLANATIONS = {
    "spam": "🤖 This looks like <b>spam</b>. Please be cautious.",
    "ham": "✅ This looks <b>not spam</b>.",
    "1": "🤖 This looks like <b>spam</b>. Please be cautious.",
    "0": "✅ This looks <b>not spam</b>.",
}


# ---------------------------
# Utilities
# ---------------------------
def explain(label_name: str) -> str:
    return EXPLANATIONS.get(label_name, f"Class: <b>{label_name}</b>")


def audio_to_text(file_path: str, language: str = "en-US") -> str:
    """
    Converts audio (wav/mp3/ogg-opus/others supported by FFmpeg) to text using Google Speech Recognition API.
    Requires FFmpeg and FLAC utilities in the system.
    Converts everything to WAV 16kHz mono before recognition for stability.
    """
    wav_path = file_path
    if not file_path.lower().endswith(".wav"):
        audio = AudioSegment.from_file(file_path)
        audio = audio.set_channels(1).set_frame_rate(16000)
        wav_path = file_path + ".wav"
        audio.export(wav_path, format="wav")

    recognizer = sr.Recognizer()
    with sr.AudioFile(wav_path) as source:
        audio_data = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio_data, language=language)
        return text
    except sr.UnknownValueError:
        # couldn't recognize speech — return empty string
        return ""
    except sr.RequestError:
        # API unavailable / quota — return empty string safely
        return ""


async def _download_file(file_id: str) -> tuple[str, bytes]:
    """
    Downloads a file from Telegram by file_id.
    Returns (filename, data_bytes)
    """
    tg_file = await bot.get_file(file_id)
    file_path = tg_file.file_path
    url = f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}"

    async with aiohttp.ClientSession() as session:
        async with session.get(url) as r:
            r.raise_for_status()
            data = await r.read()

    filename = os.path.basename(file_path) or "audio.ogg"
    return filename, data


async def _post_text_to_server(text: str) -> dict:
    """
    Sends recognized text to the server for classification (POST /classify).
    Returns server JSON response.
    """
    payload = {"text": text}
    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{SERVER_URL}/classify",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=None)
        ) as resp:
            resp.raise_for_status()
            return await resp.json()


async def _asr_then_classify(message: Message, file_id: str):
    """
    Flow: download audio -> local ASR -> send text to server -> reply to user.
    """
    try:
        await message.answer_chat_action(ChatAction.UPLOAD_DOCUMENT)
    except Exception:
        pass

    # 1) download audio from Telegram
    filename, data = await _download_file(file_id)

    # 2) save to temp file and run ASR
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, filename)
        with open(src_path, "wb") as f:
            f.write(data)

        text = audio_to_text(src_path, language=ASR_LANGUAGE)

    # 3) send recognized text to server for classification
        # 3) отправляем текст на сервер для классификации
    result = await _post_text_to_server(text or "")

    # --- normalize label and explain ---
    label_name = result.get("label_name", str(result.get("label")))
    #label_name = LABEL_ALIAS.get(label_name, label_name)  # ✅ теперь переменная определена
    explanation = explain(label_name)

    # 4) формируем и отправляем ответ клиенту
    text_preview = result.get("text") or text or ""
    reply = (
        f"{explanation}\n\n"
        f"🧩 Label: <b>{label_name}</b> (id={result.get('label')})\n"
    )

    if text_preview:
        if len(text_preview) > 400:
            text_preview = text_preview[:400] + "…"
        reply += f"\n🗣️ Text: {text_preview}"

    proba = result.get("proba")
    if isinstance(proba, dict) and proba:
        top3 = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)[:3]
        reply += "\n\n📊 Confidence: " + ", ".join(f"{k}: {v:.2f}" for k, v in top3)

    await message.answer(reply)


# ---------------------------
# Handlers
# ---------------------------
@dp.message(CommandStart())
async def start(message: Message):
    await message.answer(
        "👋 Hi! Send a voice or audio message — I'll transcribe it and predict the text class (e.g., spam vs not spam)."
    )


@dp.message(Command("help"))
async def help_cmd(message: Message):
    await message.answer(
        "Send me a voice/audio message. I will convert speech to text (Google SR) and send the text to the /classify server endpoint."
    )


@dp.message(F.voice)
async def handle_voice(message: Message):
    try:
        await _asr_then_classify(message, message.voice.file_id)
    except Exception as e:
        await message.answer(f"⚠️ Error processing voice: <code>{e}</code>")


@dp.message(F.audio)
async def handle_audio(message: Message):
    try:
        await _asr_then_classify(message, message.audio.file_id)
    except Exception as e:
        await message.answer(f"⚠️ Error processing audio: <code>{e}</code>")


# ---------------------------
# Entry point
# ---------------------------
def main():
    asyncio.run(dp.start_polling(bot))


if __name__ == "__main__":
    main()