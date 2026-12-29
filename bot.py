"""
Telegram-бот с комбинированной памятью (короткая + долгая).

Короткая память: последние SHORT_MEMORY_SIZE сообщений диалога на пользователя
                  (хранится в оперативной памяти, deque).
Долгая память:    загруженные документы (PDF / DOCX / TXT) -> чанки ->
                  эмбеддинги OpenAI -> векторная база ChromaDB (./memory).
"""

import asyncio
import logging
import os
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, TypedDict

import chromadb
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:  # pragma: no cover
    pass

try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None
try:
    import docx  # type: ignore  # python-docx
except Exception:
    docx = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("memory-bot")

PERSIST_DIR = "./memory"
UPLOADS_DIR = "./uploads"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SHORT_MEMORY_SIZE = 10
RAG_TOP_K = 5
MAX_TELEGRAM_LEN = 4000
EMBED_BATCH = 100

DEFAULT_EMBED_MODEL = "text-embedding-3-small"
DEFAULT_CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "Ты — помощник компании. Если ниже передан контекст из документа, "
    "отвечай прежде всего на его основе и не выдумывай факты, которых там нет. "
    "Если контекста нет или его недостаточно — опирайся на историю диалога и "
    "общие знания. Отвечай кратко и по делу, на языке пользователя."
)


class ChatMessage(TypedDict):
    role: str
    content: str


short_memory: Dict[int, Deque[ChatMessage]] = defaultdict(
    lambda: deque(maxlen=SHORT_MEMORY_SIZE)
)

router = Router()


def require_env(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(f"Не задана переменная окружения {var_name} (см. .env.example)")
    return value


def ensure_dirs() -> None:
    Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    Path(UPLOADS_DIR).mkdir(parents=True, exist_ok=True)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_len:
            break
        start = max(0, end - overlap)
    return chunks


def load_document(file_path: str) -> List[str]:
    path = Path(file_path)
    suffix = path.suffix.lower()
    text = ""

    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".pdf":
        if PdfReader is None:
            raise RuntimeError("Для PDF нужен пакет pypdf: pip install pypdf")
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
        text = "\n".join(pages)
    elif suffix in (".docx", ".doc"):
        if docx is None:
            raise RuntimeError("Для DOCX нужен пакет python-docx: pip install python-docx")
        document = docx.Document(str(path))
        text = "\n".join(p.text for p in document.paragraphs)
    else:
        raise RuntimeError("Поддерживаются только PDF, TXT и DOCX")

    return chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)


def get_chroma_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    return client.get_or_create_collection(
        name="long_memory", metadata={"hnsw:space": "cosine"}
    )


def embed_texts(client, texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    model = os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
    vectors: List[List[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend(d.embedding for d in resp.data)
    return vectors


def embed_chunks(client, user_id: int, doc_id: str, chunks: List[str]) -> int:
    if not chunks:
        return 0
    collection = get_chroma_collection()
    vectors = embed_texts(client, chunks)
    ids = [f"{user_id}:{doc_id}:{i}:{uuid.uuid4().hex}" for i in range(len(chunks))]
    metadatas = [
        {"user_id": str(user_id), "doc_id": doc_id, "chunk_index": i}
        for i in range(len(chunks))
    ]
    collection.upsert(ids=ids, embeddings=vectors, metadatas=metadatas, documents=chunks)
    return len(chunks)


def retrieve_context(
    client, user_id: int, question: str, top_k: int = RAG_TOP_K, doc_id: Optional[str] = None
) -> List[str]:
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []
    q_emb = embed_texts(client, [question])[0]
    where: Dict[str, object] = {"user_id": str(user_id)}
    if doc_id:
        where["doc_id"] = doc_id
    result = collection.query(query_embeddings=[q_emb], n_results=top_k, where=where)
    docs = result.get("documents") or []
    return docs[0] if docs and docs[0] else []


def chat_completion(client, messages: List[ChatMessage]) -> str:
    model = os.getenv("CHAT_MODEL", os.getenv("MODEL", DEFAULT_CHAT_MODEL))
    base = {"model": model, "messages": messages}

    modern = model.startswith("gpt-5") or model.startswith("o")
    if modern:
        completion = client.chat.completions.create(**base, max_completion_tokens=700)
    else:
        completion = client.chat.completions.create(
            **base, temperature=0.3, max_tokens=700
        )
    return completion.choices[0].message.content or ""


async def answer_with_memory(client, user_id: int, user_text: str) -> str:
    context_chunks: List[str] = []
    try:
        context_chunks = retrieve_context(client, user_id, user_text, top_k=RAG_TOP_K)
    except Exception:
        logger.exception("RAG retrieve failed")

    history = list(short_memory[user_id])

    if context_chunks:
        context_text = "\n\n".join(
            f"Фрагмент {i + 1}:\n{c}" for i, c in enumerate(context_chunks)
        )
        user_content = f"Контекст из документа:\n{context_text}\n\nВопрос: {user_text}"
    else:
        user_content = user_text

    messages: List[ChatMessage] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": user_content},
    ]

    return await asyncio.to_thread(chat_completion, client, messages)


def get_openai_client():
    from openai import OpenAI

    return OpenAI(api_key=require_env("OPENAI_API_KEY"))


async def send_long(message: Message, text: str) -> None:
    text = text or "…"
    for i in range(0, len(text), MAX_TELEGRAM_LEN):
        await message.answer(text[i : i + MAX_TELEGRAM_LEN])


@router.message(CommandStart())
async def on_start(message: Message) -> None:
    await message.answer(
        "Привет! Я бот с короткой и долгой памятью.\n\n"
        "• Отправьте PDF / TXT / DOCX — я разобью его на фрагменты, "
        "сохраню в векторной базе и буду отвечать по нему.\n"
        "• Пишите вопросы — я помню последние 10 реплик диалога.\n\n"
        "Команды:\n"
        "/reset — очистить историю диалога (короткую память)\n"
        "/forget — удалить ваши документы из векторной базы (долгую память)"
    )


@router.message(Command("reset"))
async def on_reset(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else 0
    short_memory[user_id].clear()
    await message.answer("История диалога очищена. Документы остались в базе.")


@router.message(Command("forget"))
async def on_forget(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else 0
    try:
        collection = get_chroma_collection()
        collection.delete(where={"user_id": str(user_id)})
    except Exception:
        logger.exception("Chroma delete error")
        await message.answer("Не удалось очистить базу. Попробуйте позже.")
        return
    short_memory[user_id].clear()
    await message.answer("Ваши документы и история диалога удалены.")


@router.message(F.document)
async def on_document(message: Message, bot: Bot) -> None:
    user_id = message.from_user.id if message.from_user else 0
    doc = message.document
    try:
        client = get_openai_client()
    except RuntimeError as e:
        await message.answer(str(e))
        return

    ensure_dirs()
    user_dir = Path(UPLOADS_DIR) / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    file_name = Path(doc.file_name or f"file_{uuid.uuid4().hex}").name
    save_path = user_dir / file_name

    try:
        file_info = await bot.get_file(doc.file_id)
        file_url = f"https://api.telegram.org/file/bot{bot.token}/{file_info.file_path}"
        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.get(file_url) as resp:
                resp.raise_for_status()
                save_path.write_bytes(await resp.read())
    except Exception:
        logger.exception("File download error")
        await message.answer("Не удалось скачать файл. Попробуйте ещё раз.")
        return

    try:
        chunks = load_document(str(save_path))
    except Exception as e:
        await message.answer(str(e))
        return

    if not chunks:
        await message.answer("Не удалось извлечь текст из документа.")
        return

    doc_id = uuid.uuid4().hex
    try:
        count = await asyncio.to_thread(embed_chunks, client, user_id, doc_id, chunks)
    except Exception:
        logger.exception("Embedding/Chroma error")
        await message.answer("Ошибка при сохранении в векторную базу.")
        return

    await message.answer(
        f"Документ «{file_name}» сохранён и проиндексирован. Чанков: {count}.\n"
        "Теперь задайте вопрос по документу."
    )


@router.message(F.text & ~F.via_bot & ~F.text.startswith("/"))
async def on_text(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else 0
    user_text = message.text or ""
    try:
        client = get_openai_client()
    except RuntimeError as e:
        await message.answer(str(e))
        return

    short_memory[user_id].append({"role": "user", "content": user_text})

    try:
        reply = await answer_with_memory(client, user_id, user_text)
    except Exception:
        logger.exception("Chat completion error")
        if short_memory[user_id]:
            short_memory[user_id].pop()
        await message.answer("Не удалось получить ответ от модели. Попробуйте позже.")
        return

    await send_long(message, reply)
    short_memory[user_id].append({"role": "assistant", "content": reply})


async def main() -> None:
    ensure_dirs()
    bot_token = require_env("BOT_TOKEN")
    bot = Bot(token=bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)
    logger.info("Бот с короткой и долгой памятью запущен.")
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass
