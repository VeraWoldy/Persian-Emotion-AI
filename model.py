# model.py
import os
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
import torch

from unsloth import FastLanguageModel

from config import (
    MODEL_NAME,
    TRAIN_MODEL,
    MAX_SEQ_LENGTH,
    MAX_MEMORY,
)


print("Loading Qwen3-4B...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=TRAIN_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    device_map="auto",
    max_memory=MAX_MEMORY,
)

FastLanguageModel.for_inference(model)
model.generation_config.max_length = None

DEVICE = next(model.parameters()).device

print(f"Model loaded successfully on: {DEVICE}")


def generate_response(
    messages,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.8,
):

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    )

    inputs = inputs.to(DEVICE)

    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():

        if temperature <= 0:

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

        else:

            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                use_cache=True,
            )

    generated_tokens = outputs[0][input_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    del inputs
    del outputs
    del generated_tokens

    return response.strip()
