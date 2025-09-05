import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import random
import numpy as np

from myutils import set_seed
set_seed()

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device)

def ppl(model, inputs):
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"], loss_type="classification")
        loss = outputs.loss
        perplexity = torch.exp(loss)
    return perplexity.item()

prompt = """\
Large self-supervised (pre-trained) models (such as LLMs) have transformed various data-driven fields, such as natural language processing (NLP). This advanced course aims to offer a more in-depth knowledge of these technologies.

Specifically, this year we will focus on the following topics:

- Reasoning: Understanding LLMs ability and limitations in performing complex, multi-step inference.
- Long inputs/output: Understanding LLMs ability and limitations in processing long inputs and generating long outputs.
- Efficient inference: Understanding the latest advances and hurdles in efficient inference.
"""
shuffled_prompt = prompt.split()
random.shuffle(shuffled_prompt)
shuffled_prompt = " ".join(shuffled_prompt)

inputs = tokenizer(prompt, return_tensors="pt").to(device)
shuffled_inputs = tokenizer(shuffled_prompt, return_tensors="pt").to(device)


# Calculate perplexity for original prompt
ppl_original = ppl(model, inputs)
print(f"Perplexity (original paragraph): {ppl_original:.2f}")

# Calculate perplexity for shuffled prompt
ppl_shuffled = ppl(model, shuffled_inputs)
print(f"Perplexity (shuffled paragraph): {ppl_shuffled:.2f}")


