import os
from functools import partial
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from tqdm.auto import tqdm
from myutils import set_seed
set_seed()
from strategy_qa import get_tokenized_strategy_qa_dataset
from peft import AutoPeftModelForSequenceClassification
import argparse

@torch.inference_mode()
def evaluate(tokenizer, solver, split='test'):
    assert split in ['val', 'test']
    dataset = get_tokenized_strategy_qa_dataset(tokenizer, [split])[split]
    correct = 0
    pbar = tqdm(dataset)
    for i, example in enumerate(pbar):
        label = example.pop('label')
        pred = solver(**example)
        if label == pred:
            correct += 1
        pbar.set_description(f"Running acc: {correct/(i+1):.4f}")
    print(f"Accuracy: {correct/len(dataset):.4f}")


def get_modernbert_ft_artifacts(ckpt):
    model_name = "answerdotai/ModernBERT-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if 'head' in args.ckpt:
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        dim_h = 180
        model.classifier = torch.nn.Sequential(
            torch.nn.Linear(model.config.hidden_size, dim_h),
            torch.nn.ReLU(),
            torch.nn.Linear(dim_h, 2)
        )
        if 'head.pt' not in args.ckpt:
            args.ckpt = os.path.join(args.ckpt, 'head.pt')
        model.load_state_dict(torch.load(args.ckpt), strict=False)
        # return tokenizer, lambda **x: torch.argmax(model(**x).logits, dim=-1).item()
    elif 'lora' in args.ckpt:
        model = AutoPeftModelForSequenceClassification.from_pretrained(args.ckpt)
    else:
        raise ValueError(f"Unknown ckpt type: {args.ckpt}")

    model.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    def solver(**inputs):
        input_k = ['input_ids', 'attention_mask']
        inputs = {k: torch.tensor(v)[None].to(model.device) for k, v in inputs.items() if k in input_k}
        return model(**inputs).logits.argmax().item()

    return tokenizer, solver


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--splits', type=str, default='val,test')
    args = parser.parse_args()

    print(f"Start evaluation for {args.ckpt}")

    if args.ckpt == 'gpt': # gpt-oss-20b for snaity check dataset
        from gptoss import tokenizer, solver
    else:
        tokenizer, solver = get_modernbert_ft_artifacts(args.ckpt)

    for split in args.splits.split(','):
        print(f"Evaluating on {split} set")
        evaluate(tokenizer, solver, split)

