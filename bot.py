import asyncio
import logging

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton
import firebase_admin
from firebase_admin import credentials, firestore

from config import TELEGRAM_TOKEN, FIREBASE_CRED_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

cred = credentials.Certificate(str(FIREBASE_CRED_PATH))
firebase_admin.initialize_app(cred)
db = firestore.client()

bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

keyboard = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="📷 Фото с вебкамеры"), KeyboardButton(text="🖥 Фото экрана")],
        [KeyboardButton(text="🔒 Выключить ПК"), KeyboardButton(text="🛡 Супер режим")],
        [KeyboardButton(text="👁 Зрение"), KeyboardButton(text="🎤 Детекция голоса")],
    ],
    resize_keyboard=True,
)


def _get_user_ref(chat_id: str):
    query = db.collection("users").where(filter=firestore.FieldFilter("tg_token", "==", chat_id))
    docs = list(query.stream())
    if not docs:
        return None, None
    doc = docs[0]
    return db.collection("users").document(doc.id), doc


@dp.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(
        "Привет! Я буду лично охранять твой ПК.\n"
        "Введите свой AppToken для привязки приложения.",
        reply_markup=keyboard,
    )


@dp.message(F.text == "📷 Фото с вебкамеры")
async def cmd_photo(message: Message) -> None:
    ref, _ = _get_user_ref(str(message.chat.id))
    if not ref:
        await message.answer("❌ Аккаунт не привязан.")
        return
    ref.update({"photo_flag": True})
    await message.answer("📷 Запрос на фото отправлен...")


@dp.message(F.text == "🖥 Фото экрана")
async def cmd_screenshot(message: Message) -> None:
    ref, _ = _get_user_ref(str(message.chat.id))
    if not ref:
        await message.answer("❌ Аккаунт не привязан.")
        return
    ref.update({"screenshot_flag": True})
    await message.answer("🖥 Запрос на скриншот отправлен...")


@dp.message(F.text == "🔒 Выключить ПК")
async def cmd_off(message: Message) -> None:
    ref, _ = _get_user_ref(str(message.chat.id))
    if not ref:
        await message.answer("❌ Аккаунт не привязан.")
        return
    ref.update({"off_flag": True})
    await message.answer("🔒 Команда выключения отправлена.")


@dp.message(F.text == "🛡 Супер режим")
async def cmd_super(message: Message) -> None:
    ref, doc = _get_user_ref(str(message.chat.id))
    if not ref:
        await message.answer("❌ Аккаунт не привязан.")
        return
    current = doc.get("super_flag") or False
    ref.update({"super_flag": not current})
    status = "включен ✅" if not current else "отключен ❌"
    await message.answer(f"🛡 Супер режим {status}")


@dp.message(F.text == "👁 Зрение")
async def cmd_eye(message: Message) -> None:
    ref, doc = _get_user_ref(str(message.chat.id))
    if not ref:
        await message.answer("❌ Аккаунт не привязан.")
        return
    current = doc.get("eye_flag") or False
    ref.update({"eye_flag": not current})
    status = "включен ✅" if not current else "отключен ❌"
    await message.answer(f"👁 Режим зрения {status}")


@dp.message(F.text == "🎤 Детекция голоса")
async def cmd_voice(message: Message) -> None:
    ref, doc = _get_user_ref(str(message.chat.id))
    if not ref:
        await message.answer("❌ Аккаунт не привязан.")
        return
    current = doc.get("voice_flag") or False
    ref.update({"voice_flag": not current})
    status = "включена ✅" if not current else "отключена ❌"
    await message.answer(f"🎤 Детекция голоса {status}")


@dp.message(F.text.func(lambda text: len(text) > 30))
async def cmd_bind(message: Message) -> None:
    app_token = message.text.strip()
    try:
        ref = db.collection("users").document(app_token)
        ref.update({"tg_token": str(message.chat.id)})
        await message.answer("✅ Аккаунт успешно привязан!")
    except Exception:
        await message.answer("❌ Неверный токен. Попробуйте ещё раз.")


async def main() -> None:
    logger.info("Бот запущен")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
