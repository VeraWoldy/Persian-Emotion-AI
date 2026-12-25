# emotion.py

import re
import json

from model import generate_response

from config import (
    DEFAULT_EMOTION,
    MAX_NEW_TOKENS_EMOTION,
    EMOTION_INSTRUCTIONS,
)


BASE_DIR = __import__("pathlib").Path(__file__).resolve().parent

emotion_prompt = (
    BASE_DIR / "prompts" / "emotion.txt"
).read_text(encoding="utf-8").strip()


def detect_emotion(user_message):

    messages = [
        {
            "role": "system",
            "content": emotion_prompt,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    result = generate_response(
        messages=messages,
        max_new_tokens=MAX_NEW_TOKENS_EMOTION,
        temperature=0,
    )
    #print(f"\n[DEBUG] Raw Emotion Output: {result!r}")
    match = re.search(
        r'\{.*?\}',
        result,
        re.DOTALL,
    )

    if not match:
        print("Warning: Invalid emotion JSON.")
        return DEFAULT_EMOTION, 0.0

    try:

        data = json.loads(match.group())

        emotion = data.get(
            "emotion",
            DEFAULT_EMOTION,
        )
        intensity = data.get("intensity", 0.0)

        if (
            not isinstance(emotion, str)
            or emotion not in EMOTION_INSTRUCTIONS
        ):
            print("Warning: Unknown emotion.")
            return DEFAULT_EMOTION, 0.0

        try:
            intensity = float(intensity)

            if not 0<= intensity <= 1:
                raise ValueError()

        except (ValueError, TypeError):
            intensity = 0.0

        if intensity < 0.4 and emotion != "معمولی":
            emotion = DEFAULT_EMOTION

        return emotion, intensity

    except (json.JSONDecodeError, AttributeError):

        print("Warning: JSON parsing failed.")
        return DEFAULT_EMOTION, 0.0
