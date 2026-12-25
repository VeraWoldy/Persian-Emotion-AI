import json
from pathlib import Path
from datasets import Dataset

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATASET_PATH = BASE_DIR / "dataset_emotion.jsonl"
PROMPT_PATH = PROJECT_DIR / "prompts" / "training.txt"


SYSTEM_PROMPT = PROMPT_PATH.read_text(
    encoding="utf-8"
).strip()


def load_dataset():

    samples = []

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            item = json.loads(line)

            user_message = next(
                msg["content"]
                for msg in item["messages"]
                if msg["role"] == "user"
            )

            target = {
                "emotion": item["emotion"],
                "intensity": item["intensity"],
                "response": item["response"],
            }

            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
                {
                    "role": "assistant",
                    "content": json.dumps(
                        target,
                        ensure_ascii=False
                    ),
                },
            ]

            samples.append({
                "messages": messages
            })

    print(f"Loaded {len(samples)} samples.")

    return Dataset.from_list(samples)
