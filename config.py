# config.py

MODEL_NAME = "amiralifirouzi/Cassandane-qwen3-4b-persian-lora"
TRAIN_MODEL = "outputs/lora_adapter"

MAX_SEQ_LENGTH = 2048

MAX_NEW_TOKENS_EMOTION = 100
MAX_NEW_TOKENS_RESPONSE = 300
MAX_NEW_TOKENS_INTENT = 100

TEMPERATURE_RESPONSE = 0.7
TOP_P_RESPONSE = 0.8

DEFAULT_EMOTION = "نامعلوم"

MAX_MEMORY = {
    0: "4GiB",
    "cpu": "18GiB",
}

EMOTION_INSTRUCTIONS = {
    "خوشحالی": "خوشحالی",
    "عصبانی": "عصبانی",
    "غمگین": "غمگین",
    "هیجانی": "هیجانی",
    "اضطراب": "اضطراب",
    "خسته": "خسته",
    "معمولی": "معمولی",
    "نامعلوم":"نامعلوم"
}
