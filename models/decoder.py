import torch
import torch.nn as nn


class CaptionDecoder(nn.Module):
    def __init__(self, embed_dim, hidden_dim, vocab_size, num_layers=1):
        """
        Args:
            embed_dim: same as encoder output (256)
            hidden_dim: LSTM hidden size (512 recommended)
            vocab_size: total words in vocab
        """
        super(CaptionDecoder, self).__init__()

        self.embed = nn.Embedding(vocab_size, embed_dim)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features, captions):
        """
        Args:
            features: (B, embed_dim)
            captions: (B, seq_len)

        Returns:
            outputs: (B, seq_len, vocab_size)
        """

        # Remove last word (<END>) during training
        captions = captions[:, :-1]

        # Convert words → embeddings
        embeddings = self.embed(captions)   # (B, seq_len, embed_dim)

        # Add image feature at beginning
        features = features.unsqueeze(1)    # (B, 1, embed_dim)
        inputs = torch.cat((features, embeddings), dim=1)

        # Pass through LSTM
        outputs, _ = self.lstm(inputs)

        # Convert to vocab scores
        outputs = self.fc(outputs)

        return outputs


    def generate(self, features, max_len=20, start_token=1, end_token=2):
        """
        Generate caption during inference
        """

        result = []

        inputs = features.unsqueeze(1)   # (1, 1, embed_dim)
        states = None

        for _ in range(max_len):
            outputs, states = self.lstm(inputs, states)
            outputs = self.fc(outputs.squeeze(1))

            predicted = outputs.argmax(1)

            word_id = predicted.item()
            result.append(word_id)

            if word_id == end_token:
                break

            inputs = self.embed(predicted).unsqueeze(1)

        return result
if __name__ == "__main__":
    decoder = CaptionDecoder(embed_dim=256, hidden_dim=512, vocab_size=5000)

    features = torch.randn(4, 256)
    captions = torch.randint(0, 5000, (4, 10))

    out = decoder(features, captions)

    print("Output shape:", out.shape)