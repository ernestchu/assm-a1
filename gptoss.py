import re
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "openai/gpt-oss-20b"

_tokenizer = AutoTokenizer.from_pretrained(model_id)
_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype="auto",
)

def tokenizer(message):
    messages = [
        {
            "role": "user",
            "content": f"{message}\nGive your final answer in only yes or no."
         },
    ]

    return _tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

def solver(**inputs):
    input_k = ['input_ids', 'attention_mask']
    inputs = {k: torch.tensor(v).to(_model.device) for k, v in inputs.items() if k in input_k}
    generated = _model.generate(**inputs, max_new_tokens=1000)
    output = _tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:])
    ans = re.findall(r"(?<=<\|channel\|>final<\|message\|>)(.*?)(?=<\|return\|>)", output, flags=re.DOTALL)
    if not ans:
        return random.randrange(2)
    ans = ans[-1]
    y_flag = 'y' in ans.lower()
    n_flag = 'n' in ans.lower()
    if y_flag and not n_flag:
        return 1
    elif n_flag and not y_flag:
        return 0
    else:
        return random.randrange(2)

if __name__ == "__main__":
    model = _model
    tokenizer = _tokenizer

    messages = [
        {
            "role": "user",
            "content": """\
Fact 1: The tibia is a bone in the lower leg\nFact 2: Floor exercises are a program in gymnastics competitions\nFact 3: Gymnastics requires use of arms and legs, as well as other parts of the body\n\nQuestion: Is the tibia required for floor exercises?\nGive your final answer in only yes or no."""
         },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    generated = model.generate(**inputs, max_new_tokens=1000)
    print(tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:]))

