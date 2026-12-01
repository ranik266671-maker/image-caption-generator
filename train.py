import argparse
import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from model import ImageCaptionModel
from dataset import Vocabulary, get_loader, default_transform


def parse_args():

    parser = argparse.ArgumentParser(
        description="CNN LSTM Image Caption Generator"
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--embed-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--img-size", type=int, default=224)

    parser.add_argument("--root-dir", type=str, default="dataset")
    parser.add_argument(
        "--captions-file",
        type=str,
        default="dataset/captions.txt"
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints_new"
    )

    parser.add_argument(
        "--log-dir",
        type=str,
        default="runs_new"
    )

    return parser.parse_args()


def train(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Read captions
    all_captions = []

    with open(args.captions_file, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            if "," in line:
                parts = line.split(",", 1)
                caption = parts[1].strip()

            elif "\t" in line:
                parts = line.split("\t", 1)
                caption = parts[1].strip()

            else:
                parts = line.split(" ", 1)
                caption = parts[1].strip() if len(parts) > 1 else ""

            if caption:
                all_captions.append(caption)

    if len(all_captions) == 0:
        raise ValueError("No captions found in captions.txt")

    print("Total captions:", len(all_captions))

    # Build vocabulary
    vocab = Vocabulary(freq_threshold=5)
    vocab.build_from_captions(all_captions)

    print("Vocabulary size:", len(vocab))

    # Image transformation
    transform = default_transform(img_size=args.img_size)

    # Load dataset
    loader = get_loader(
        root_dir=args.root_dir,
        captions_file=args.captions_file,
        vocab=vocab,
        batch_size=args.batch_size,
        transform=transform,
        num_workers=0
    )

    if len(loader.dataset) == 0:
        raise ValueError("No valid image-caption pairs found.")

    print("Training image-caption pairs:", len(loader.dataset))

    # Create model
    model = ImageCaptionModel(
        vocab_size=len(vocab),
        embed_size=args.embed_size,
        hidden_size=args.hidden_size
    ).to(device)

    # Loss function
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.stoi["<pad>"]
    )

    # Optimizer
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr
    )

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    writer = SummaryWriter(args.log_dir)

    try:

        for epoch in range(1, args.epochs + 1):

            model.train()
            model.cnn.eval()

            total_loss = 0.0
            total_batches = 0

            for images, targets, lengths in loader:

                images = images.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()

                outputs = model(images, targets)

                expected = targets[:, 1:]

                loss = criterion(
                    outputs.reshape(-1, outputs.size(-1)),
                    expected.reshape(-1)
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

                total_loss += loss.item()
                total_batches += 1

            average_loss = total_loss / max(total_batches, 1)

            print(
                f"Epoch [{epoch}/{args.epochs}] "
                f"Loss: {average_loss:.4f}"
            )

            writer.add_scalar(
                "Loss/epoch",
                average_loss,
                epoch
            )

            # Save checkpoint
            checkpoint_path = os.path.join(
                args.checkpoint_dir,
                f"epoch_{epoch}.pt"
            )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "vocab": vocab,
                    "args": args
                },
                checkpoint_path
            )

            print("Checkpoint saved:", checkpoint_path)

    finally:

        writer.close()

    print("Training completed successfully!")


if __name__ == "__main__":
    args = parse_args()
    train(args)