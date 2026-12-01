import os
from collections import Counter
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


class Vocabulary:

    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold

        self.itos = {
            0: '<pad>',
            1: '<start>',
            2: '<end>',
            3: '<unk>'
        }

        self.stoi = {
            token: idx
            for idx, token in self.itos.items()
        }

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenize(text):
        return text.lower().split()

    def build_from_captions(self, captions):

        counter = Counter()

        for caption in captions:
            counter.update(self.tokenize(caption))

        idx = len(self.itos)

        for word, count in counter.items():

            if count >= self.freq_threshold:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1

    def numericalize(self, text):

        tokens = [self.stoi['<start>']]

        tokens += [
            self.stoi.get(token, self.stoi['<unk>'])
            for token in self.tokenize(text)
        ]

        tokens.append(self.stoi['<end>'])

        return tokens


class CaptionDataset(Dataset):
    def __init__(self, root_dir, captions_file, vocab, transform=None):
        self.root_dir = root_dir
        self.vocab = vocab
        self.transform = transform

        self.captions = []
        valid_count = 0
        skipped_count = 0

        with open(captions_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # Handle comma-separated format: image_name,caption
                if ',' in line:
                    parts = line.split(',', 1)
                    img_name = parts[0].strip()
                    caption = parts[1].strip() if len(parts) > 1 else ''
                elif '\t' in line:
                    img_name, caption = line.split('\t', 1)
                    img_name = img_name.strip()
                    caption = caption.strip()
                else:
                    parts = line.split(' ', 1)
                    img_name = parts[0].strip().split('#')[0]
                    caption = parts[1].strip() if len(parts) > 1 else ''

                # Check if image actually exists in Images folder
                img_path = os.path.join(self.root_dir, 'Images', img_name)
                if not os.path.exists(img_path):
                    skipped_count += 1
                    continue

                self.captions.append((img_name, caption))
                valid_count += 1

        print(f"Valid image-caption pairs: {valid_count}")
        print(f"Skipped (image not found): {skipped_count}")

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_name, caption = self.captions[idx]
        img_path = os.path.join(self.root_dir, 'Images', img_name)
        image = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            image = self.transform(image)

        numericalized = self.vocab.numericalize(caption)
        target = torch.tensor(numericalized, dtype=torch.long)
        return image, target


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    lengths = [len(t) for t in targets]

    targets_padded = torch.zeros(len(targets), max(lengths), dtype=torch.long)
    for i, t in enumerate(targets):
        targets_padded[i, : lengths[i]] = t

    return images, targets_padded, lengths


def get_loader(root_dir, captions_file, vocab, batch_size=32, transform=None, num_workers=2):
    dataset = CaptionDataset(root_dir, captions_file, vocab, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    return loader


def default_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])