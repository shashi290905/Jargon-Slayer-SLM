
import os
import json
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPTER_DIR = os.path.join(PROJECT_DIR, "Model_V3")
PROMPT_PATH = os.path.join(PROJECT_DIR, "system_prompt.txt")

# CPU configuration
torch.set_num_threads(4)


def load_model():

    print("Loading Jargon Slayer V3 on CPU...")

    with open(PROMPT_PATH, "r", encoding="utf-8") as file:
        system_prompt = file.read()

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_DIR,
        is_trainable=False
    )

    model.eval()

    print("Jargon Slayer V3 loaded successfully on CPU!")

    return model, tokenizer, system_prompt


def predict_message(message, model, tokenizer, system_prompt):

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    )

    inputs = {
        key: value.to("cpu")
        for key, value in inputs.items()
    }

    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
        )

    generated_tokens = outputs[0][input_length:]

    raw_output = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    try:

        start = raw_output.find("{")
        end = raw_output.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("No JSON object found.")

        prediction = json.loads(raw_output[start:end + 1])

        required_fields = [
            "item",
            "quantity",
            "unit",
            "color",
            "intent"
        ]

        if not isinstance(prediction, dict):
            raise ValueError("Output is not a JSON object.")

        if not all(field in prediction for field in required_fields):
            raise ValueError("Required fields are missing.")

        return prediction, raw_output, True

    except (ValueError, json.JSONDecodeError) as error:

        return {
            "error": str(error)
        }, raw_output, False
