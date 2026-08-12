import streamlit as st
import torch
from PIL import Image
from models.encoder import ImageEncoder, get_transform
from models.decoder import CaptionDecoder

@st.cache_resource
def load_model():
    checkpoint = torch.load("weights/best_model.pth", map_location="cpu")
    word2idx   = checkpoint["word2idx"]
    idx2word   = {v: k for k, v in word2idx.items()}
    encoder = ImageEncoder(checkpoint["embed_dim"])
    decoder = CaptionDecoder(checkpoint["embed_dim"], checkpoint["hidden_dim"], checkpoint["vocab_size"])
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    encoder.eval()
    decoder.eval()
    return encoder, decoder, word2idx, idx2word

def generate_caption(encoder, decoder, word2idx, idx2word, image):
    transform = get_transform()
    tensor = transform(image.convert("RGB")).unsqueeze(0)  # (1, 3, 224, 224)
    with torch.no_grad():
        # Match train.py exactly: backbone -> pool -> projector only.
        # Do NOT call encoder(tensor) directly — that also runs bn/relu/dropout,
        # which the decoder never saw during training (train.py only used
        # encoder.projector(feats) on raw cached 1280-dim features).
        raw = encoder.backbone(tensor)                     # (1, 1280, H, W)
        raw = encoder.pool(raw).view(raw.size(0), -1)       # (1, 1280)
        feat = encoder.projector(raw)                       # (1, 256)
        ids  = decoder.generate(
            feat,                                          # pass full (1, 256)
            start_token=word2idx["<START>"],
            end_token=word2idx["<END>"]
        )
    words = [idx2word.get(i, "") for i in ids
             if i not in (word2idx.get("<START>"), word2idx.get("<END>"), word2idx.get("<PAD>"))]
    return " ".join(words).strip() or "Could not generate caption."

# ── UI ──────────────────────────────────────────────────────────────────────
st.title("🖼️ Image Caption Bot")
st.write("Upload any image and the AI will describe it.")

encoder, decoder, word2idx, idx2word = load_model()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded)
    #st.image(image, use_column_width=True)
    st.image(image, use_container_width=True)
    with st.spinner("Generating caption..."):
        caption = generate_caption(encoder, decoder, word2idx, idx2word, image)
    st.success(f"📝 **{caption}**")
