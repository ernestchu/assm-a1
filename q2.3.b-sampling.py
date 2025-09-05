import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import random
import numpy as np

from myutils import set_seed
set_seed()

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)

prompt = "Once upon a time"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

def greedy():
    return model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        top_k=None,
        # pad_token_id=tokenizer.eos_token_id
    )

output = greedy()
print("=" * 20, "Greedy Decoding", "=" * 20)
print(tokenizer.decode(output[0], skip_special_tokens=True))

for temp in [0, 0.3, 0.6, 0.9, 1.2, 1.5]:
    if temp == 0:
        ouput = greedy()
    else:
        output = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            top_k=None,
            temperature=temp,
            # pad_token_id=tokenizer.eos_token_id
        )

    print("=" * 20, f"Temperature Sampling (T = {temp})", "=" * 20)
    print(tokenizer.decode(output[0], skip_special_tokens=True))

