import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class CaptionDecoder(nn.Module):
    def __init__(self, embed_dim, hidden_dim, vocab_size, num_layers=1):
        super(CaptionDecoder, self).__init__()

        self.embed = nn.Embedding(vocab_size, embed_dim)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features, captions, lengths):
        """
        Args:
            features: (B, embed_dim)
            captions: (B, seq_len)
            lengths: list of caption lengths
        """

        # Remove <END>
        captions = captions[:, :-1]

        # Embeddings
        embeddings = self.embed(captions)

        # Add image feature
        features = features.unsqueeze(1)
        inputs = torch.cat((features, embeddings), dim=1)

        # Adjust lengths
        lengths = [l - 1 for l in lengths]

        # Pack sequence
        packed = pack_padded_sequence(
            inputs,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        packed_outputs, _ = self.lstm(packed)

        outputs = self.fc(packed_outputs[0])

        return outputs


    def generate(self, features, max_len=20, start_token=1, end_token=2):
        result = []

        inputs = features.unsqueeze(1)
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
    lengths = [10, 9, 8, 7]

    out = decoder(features, captions, lengths)

    print("Output shape:", out.shape)