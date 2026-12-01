import os
import torch
from PIL import Image
from nltk.translate.bleu_score import (
    corpus_bleu,
    SmoothingFunction
)

from model import ImageCaptionModel
from dataset import Vocabulary, default_transform


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = "checkpoints_new/epoch_20.pt"
CAPTIONS_FILE = "dataset/captions.txt"
IMAGE_DIR = "dataset/Images"


def load_model():

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    vocab = checkpoint["vocab"]
    args = checkpoint["args"]

    model = ImageCaptionModel(
        vocab_size=len(vocab),
        embed_size=args.embed_size,
        hidden_size=args.hidden_size
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab


def tokenize(text):
    return text.lower().strip().split()


def evaluate():

    print("Loading model...", flush=True)

    model, vocab = load_model()
    transform = default_transform(img_size=224)

    # Group all captions belonging to the same image
    image_captions = {}

    with open(CAPTIONS_FILE, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line or "," not in line:
                continue

            image_name, actual_caption = line.split(",", 1)
            image_name = image_name.strip()

            image_path = os.path.join(IMAGE_DIR, image_name)

            if not os.path.exists(image_path):
                continue

            if image_name not in image_captions:
                image_captions[image_name] = []

            image_captions[image_name].append(
                tokenize(actual_caption)
            )

    image_names = list(image_captions.keys())

    print("Total unique images:", len(image_names), flush=True)

    references = []
    predictions = []

    total = len(image_names)

    with torch.inference_mode():

        for index, image_name in enumerate(image_names, start=1):

            image_path = os.path.join(IMAGE_DIR, image_name)

            try:
                with Image.open(image_path) as img:
                    image = img.convert("RGB")
                    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

                predicted_words = model.generate(
                    image_tensor,
                    vocab,
                    max_len=25,
                    device=DEVICE,
                    greedy=False,
                    beam_width=3
                )

                predicted_caption = " ".join(predicted_words)

                references.append(image_captions[image_name])
                predictions.append(tokenize(predicted_caption))

                print(
                    f"Progress: {index}/{total} | "
                    f"Caption: {predicted_caption}",
                    flush=True
                )

            except Exception as e:
                print(f"Error with {image_name}: {e}", flush=True)

    if not references:
        print("No valid images evaluated.")
        return

    print("\nEvaluation completed!", flush=True)
    print("Total images evaluated:", len(references))

    smoothing = SmoothingFunction().method1

    for n in range(1, 5):

        weights = tuple(
            1.0 / n if i < n else 0.0
            for i in range(4)
        )

        score = corpus_bleu(
            references,
            predictions,
            weights=weights,
            smoothing_function=smoothing
        )

        print(
            f"BLEU-{n}: {score:.4f} ({score * 100:.2f}%)",
            flush=True
        )


if __name__ == "__main__":
    evaluate()