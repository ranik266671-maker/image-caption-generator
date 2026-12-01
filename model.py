import torch
import torch.nn as nn
import torchvision.models as models


class ImageCaptionModel(nn.Module):

    def __init__(self, vocab_size, embed_size=256, hidden_size=512):
        super(ImageCaptionModel, self).__init__()

        # CNN: ResNet50
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

        self.cnn = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        # Freeze CNN parameters
        for param in self.cnn.parameters():
            param.requires_grad = False

        # Image feature projection
        self.image_projection = nn.Linear(
            2048, embed_size
        )

        # Word embedding
        self.embedding = nn.Embedding(
            vocab_size, embed_size
        )

        # LSTM
        self.lstm = nn.LSTM(
            embed_size,
            hidden_size,
            batch_first=True
        )

        # Output layer
        self.fc = nn.Linear(
            hidden_size, vocab_size
        )

    def forward(self, images, captions, lengths=None):

        batch_size = images.size(0)

        # Extract image features
        features = self.cnn(images)
        features = features.reshape(batch_size, -1)

        features = self.image_projection(features)

        # Remove start and end tokens from input
        embeddings = self.embedding(captions[:, 1:-1])

        # Combine image and word embeddings
        inputs = torch.cat(
            (features.unsqueeze(1), embeddings),
            dim=1
        )

        # LSTM
        outputs, _ = self.lstm(inputs)

        # Predict vocabulary scores
        outputs = self.fc(outputs)

        return outputs

    def generate(
        self,
        image,
        vocab,
        max_len=25,
        device='cpu',
        greedy=False,
        beam_size=3,
        beam_width=None,
        **kwargs
    ):

        if beam_width is not None:
            beam_size = beam_width

        self.eval()

        with torch.no_grad():

            image = image.to(device)

            # Extract image features
            features = self.cnn(image)
            features = features.reshape(image.size(0), -1)

            features = self.image_projection(features)

            start_id = vocab.stoi['<start>']
            end_id = vocab.stoi['<end>']

            blocked_ids = [
                vocab.stoi[token]
                for token in ('<pad>', '<start>', '<unk>')
                if token in vocab.stoi
            ]

            # Initial LSTM state from image
            lstm_out, (h, c) = self.lstm(
                features.unsqueeze(1)
            )

            logits = self.fc(lstm_out.squeeze(1))

            def get_log_probs(logits):
                log_probs = torch.log_softmax(logits, dim=-1)

                for token_id in blocked_ids:
                    log_probs[:, token_id] = float('-inf')

                return log_probs

            # Greedy decoding
            if greedy:

                generated = []

                for _ in range(max_len):

                    log_probs = get_log_probs(logits)

                    predicted = log_probs.argmax(dim=-1)
                    word_id = predicted.item()

                    if word_id == end_id:
                        break

                    generated.append(word_id)

                    word_input = self.embedding(
                        predicted
                    ).unsqueeze(1)

                    lstm_out, (h, c) = self.lstm(
                        word_input, (h, c)
                    )

                    logits = self.fc(lstm_out.squeeze(1))

            # Beam Search decoding
            else:

                log_probs = get_log_probs(logits)

                k = min(beam_size, log_probs.size(-1))

                top_scores, top_ids = log_probs.topk(
                    k, dim=-1
                )

                beams = []

                for i in range(k):
                    beams.append({
                        'ids': [top_ids[0, i].item()],
                        'score': top_scores[0, i].item(),
                        'h': h.clone(),
                        'c': c.clone()
                    })

                completed = []

                for _ in range(1, max_len):

                    candidates = []

                    for beam in beams:

                        last_id = beam['ids'][-1]

                        if last_id == end_id:
                            completed.append(beam)
                            continue

                        token = torch.tensor(
                            [last_id],
                            device=device
                        )

                        word_input = self.embedding(
                            token
                        ).unsqueeze(1)

                        lstm_out, (h2, c2) = self.lstm(
                            word_input,
                            (beam['h'], beam['c'])
                        )

                        next_logits = self.fc(
                            lstm_out.squeeze(1)
                        )

                        next_log_probs = get_log_probs(
                            next_logits
                        )

                        next_scores, next_ids = next_log_probs.topk(
                            k, dim=-1
                        )

                        for j in range(k):

                            new_id = next_ids[0, j].item()

                            candidates.append({
                                'ids': beam['ids'] + [new_id],
                                'score': (
                                    beam['score']
                                    + next_scores[0, j].item()
                                ),
                                'h': h2.clone(),
                                'c': c2.clone()
                            })

                    if not candidates:
                        break

                    candidates.sort(
                        key=lambda x: x['score'],
                        reverse=True
                    )

                    beams = candidates[:beam_size]

                completed.extend(beams)

                best = max(
                    completed,
                    key=lambda x: (
                        x['score'] /
                        (len(x['ids']) ** 0.7)
                    )
                )

                generated = best['ids']

        # Convert word IDs into caption
        caption = []

        for idx in generated:

            word = vocab.itos.get(idx, '<unk>')

            if word in ('<start>', '<end>', '<pad>', '<unk>'):
                continue

            caption.append(word)

        return caption