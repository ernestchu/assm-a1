import os
from functools import partial
import argparse
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import random
import numpy as np
from datasets import load_dataset, DatasetDict
import evaluate
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm

from myutils import set_seed
set_seed()
from strategy_qa import get_tokenized_strategy_qa_dataset


def main(args):
    model_name = "answerdotai/ModernBERT-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer = partial(tokenizer, padding="max_length", truncation=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        reference_compile=False,
    )
    if args.train_type == "head":
        dim_h = 180
        model.classifier = torch.nn.Sequential(
            torch.nn.Linear(model.config.hidden_size, dim_h),
            torch.nn.ReLU(),
            torch.nn.Linear(dim_h, 2)
        )
        for name, param in model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        # print trainble parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        print(f"trainable params: {trainable_params} || all params: {all_params} || trainable: {trainable_params/all_params:.4f}")
    elif args.train_type == "lora":
        lora_config = LoraConfig(
            r=1,
            lora_alpha=32,
            target_modules=["Wo"],
            task_type="SEQ_CLS",
        )
        model = get_peft_model(model, lora_config)
        # print trainble parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        print(f"trainable params: {trainable_params} || all params: {all_params} || trainable: {trainable_params/all_params:.4f}")

    dataset = get_tokenized_strategy_qa_dataset(tokenizer)


    # Make sure datasets return torch tensors
    def collate_fn(batch):
        input_ids = torch.tensor([example['input_ids'] for example in batch])
        attention_mask = torch.tensor([example['attention_mask'] for example in batch])
        labels = torch.tensor([example['label'] for example in batch])
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    train_loader = DataLoader(dataset["train"], batch_size=16, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(dataset["val"], batch_size=16, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    max_steps = 3002
    save_every = 100
    steps = 0
    log_dir = f"./logs/{args.train_type}/version"
    i_ = 0
    while os.path.exists(f"{log_dir}_{i_}"):
        i_ += 1
    log_dir = f"{log_dir}_{i_}"
    writer = SummaryWriter(log_dir=log_dir)

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    while True:
        # -----------------------------
        # Training
        # -----------------------------
        model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        pbar = tqdm(train_loader)
        for batch in pbar:
            if steps >= max_steps:
                break
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            writer.add_scalar("Train/LR", lr_scheduler.get_last_lr()[0], steps)

            loss = loss.item()
            total_loss += loss

            # bookkeeping
            preds = torch.argmax(outputs.logits.detach(), dim=-1)
            correct = (preds == labels).sum().item()
            total_correct += correct
            total_samples += labels.size(0)
            batch_accuracy = correct / labels.size(0)

            steps += 1
            pbar.set_description(f"Step {steps}/{max_steps} - Loss/Acc: {loss:.2f}/{batch_accuracy*100:.1f}")
            writer.add_scalar("Train/Loss", loss, steps)
            writer.add_scalar("Train/Accuracy", batch_accuracy, steps)

            if steps % save_every == 0 or steps >= max_steps:
                avg_train_loss = total_loss / total_samples
                avg_train_accuracy = total_correct / total_samples
                total_loss = 0
                total_correct = 0
                total_samples = 0
                writer.add_scalar("Train/Average_Loss", avg_train_loss, steps)
                writer.add_scalar("Train/Average_Accuracy", avg_train_accuracy, steps)

                # -----------------------------
                # Validation
                # -----------------------------
                model.eval()
                total_loss, correct, total = 0, 0, 0
                with torch.no_grad():
                    for batch in tqdm(val_loader, desc=f"Step {steps}/{max_steps} - Validation"):
                        input_ids = batch["input_ids"].to(device)
                        attention_mask = batch["attention_mask"].to(device)
                        labels = batch["labels"].to(device)

                        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                        logits = outputs.logits

                        total_loss += loss.item()
                        preds = torch.argmax(logits, dim=-1)
                        correct += (preds == labels).sum().item()
                        total += labels.size(0)

                avg_val_loss = total_loss / len(val_loader)
                val_accuracy = correct / total
                writer.add_scalar("Val/Loss", avg_val_loss, steps)
                writer.add_scalar("Val/Accuracy", val_accuracy, steps)

                print(f"Step {steps}/{max_steps} | Train Loss: {avg_train_loss:.4f} | "
                      f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.4f}")

                model_save_dir = f"{log_dir}/models/step{steps:04}_valacc{int(val_accuracy*10000)}"
                os.makedirs(model_save_dir, exist_ok=True)
                if args.train_type == "head":
                    torch.save({name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}, model_save_dir + "/head.pt")
                elif args.train_type == "lora":
                    model.save_pretrained(model_save_dir)
                model.train()


    breakpoint()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_type", type=str, required=True, help="head or lora")
    args = parser.parse_args()
    assert args.train_type in ["head", "lora"]
    main(args)

