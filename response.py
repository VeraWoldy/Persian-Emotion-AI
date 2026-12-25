from pathlib import Path

from model import generate_response

from config import (
    EMOTION_INSTRUCTIONS,
    MAX_NEW_TOKENS_RESPONSE,
    TEMPERATURE_RESPONSE,
    TOP_P_RESPONSE,
)


BASE_DIR = Path(__file__).resolve().parent

base_response_prompt = (
    BASE_DIR / "prompts" / "base_response.txt"
).read_text(encoding="utf-8").strip()


def generate_chat_response(
    user_message,
    emotion,
    intensity,
    conversation_history=None,
):

    emotion_instruction = EMOTION_INSTRUCTIONS.get(
        emotion,
        "نامعلوم",
    )

    system_prompt = (
        base_response_prompt
        + "\n\n"
        + f"احساس تشخیص داده شده کاربر: {emotion_instruction}\n"
        + f"شدت احساس کاربر: {intensity}"
    )


    # Build messages
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]


    # Short-term conversation history
    if conversation_history:
        messages.extend(conversation_history)


    # Current user message
    messages.append({
        "role": "user",
        "content": user_message,
    })


    return generate_response(
        messages=messages,
        max_new_tokens=MAX_NEW_TOKENS_RESPONSE,
        temperature=TEMPERATURE_RESPONSE,
        top_p=TOP_P_RESPONSE,
    )
