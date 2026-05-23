import pickle
import torch
from nltk.translate.bleu_score import corpus_bleu
from models.encoder import ImageEncoder
from models.decoder import CaptionDecoder

checkpoint = torch.load("weights/best_model.pth", map_location="cpu")
word2idx = checkpoint["word2idx"]
idx2word = {v: k for k, v in word2idx.items()}

embed_dim = checkpoint["embed_dim"]
hidden_dim = checkpoint["hidden_dim"]
vocab_size = checkpoint["vocab_size"]

encoder = ImageEncoder(embed_dim)
decoder = CaptionDecoder(embed_dim, hidden_dim, vocab_size)

encoder.load_state_dict(checkpoint["encoder"])
decoder.load_state_dict(checkpoint["decoder"])

encoder.eval()
decoder.eval()

with open("data/processed/val_pairs.pkl", "rb") as f:
    val_pairs = pickle.load(f)

with open("data/processed/image_features.pkl", "rb") as f:
    image_features = pickle.load(f)

references = []
hypotheses = []

with torch.no_grad():
    for img_name, caption_ids in val_pairs[:500]:
        if img_name not in image_features:
            continue

        feat = torch.tensor(image_features[img_name], dtype=torch.float32).unsqueeze(0)
        img_embed = encoder.projector(feat)

        predicted_ids = decoder.generate(
            img_embed,
            start_token=word2idx["<START>"],
            end_token=word2idx["<END>"]
        )

        pred_words = [
            idx2word.get(i, "<UNK>")
            for i in predicted_ids
            if i not in (
                word2idx["<START>"],
                word2idx["<END>"],
                word2idx["<PAD>"]
            )
        ]

        ref_words = [
            idx2word.get(i, "<UNK>")
            for i in caption_ids
            if i not in (
                word2idx["<START>"],
                word2idx["<END>"],
                word2idx["<PAD>"]
            )
        ]

        hypotheses.append(pred_words)
        references.append([ref_words])

bleu1 = corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0))
bleu4 = corpus_bleu(references, hypotheses, weights=(0.25, 0.25, 0.25, 0.25))

print(f"BLEU-1: {bleu1:.4f}")
print(f"BLEU-4: {bleu4:.4f}")