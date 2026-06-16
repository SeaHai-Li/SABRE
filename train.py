import argparse
import os
import random

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data import CMREDataset, sabre_collate_fn
from model import SABRE


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train SABRE on CMRE-style data.")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--save_name", type=str, default="sabre")
    parser.add_argument("--model_name", type=str, default="hfl/chinese-bert-wwm-ext")
    parser.add_argument("--prompt_type", type=str, default="cn_detailed", choices=["cn_detailed", "cn_simple", "en", "no"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--neg_ratio", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def get_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def train():
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_set = CMREDataset(args.train_file)
    collate_fn = lambda batch: sabre_collate_fn(
        batch,
        tokenizer,
        device,
        neg_ratio=args.neg_ratio,
        prompt_type=args.prompt_type,
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    model = SABRE(args.model_name).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        args.warmup_steps,
        len(train_loader) * args.epochs,
    )

    best_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        losses = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for batch in progress:
            optimizer.zero_grad()
            loss, _, _ = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["span_idx"],
                batch["rel_labels"],
                batch["entity_labels"],
            )
            loss.backward()
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            progress.set_postfix(loss=f"{np.mean(losses):.4f}")

        avg_loss = float(np.mean(losses))
        last_path = os.path.join(args.output_dir, f"{args.save_name}_last.pt")
        torch.save(model.state_dict(), last_path)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(args.output_dir, f"{args.save_name}_best.pt")
            torch.save(model.state_dict(), best_path)


if __name__ == "__main__":
    train()
