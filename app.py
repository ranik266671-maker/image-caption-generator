import streamlit as st
import torch
from PIL import Image

from model import ImageCaptionModel
from dataset import Vocabulary, default_transform


# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="CNN + LSTM Image Caption Generator",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ CNN + LSTM Image Caption Generator")
st.write("Upload your trained model checkpoint (`.pt`) and an image to generate a caption.")


# ------------------------------------------------------------------
# Load model from uploaded checkpoint
# ------------------------------------------------------------------

@st.cache_resource
def load_checkpoint_model(checkpoint_bytes, device):
    """
    Load trained model and vocabulary from checkpoint.
    """
    tmp_path = "temp_checkpoint.pt"

    with open(tmp_path, "wb") as f:
        f.write(checkpoint_bytes)

    checkpoint = torch.load(
        tmp_path,
        map_location=device,
        weights_only=False
    )

    print("Loaded checkpoint epoch:", checkpoint["epoch"])
    print("Vocabulary size:", len(checkpoint["vocab"]))
    print("Model device:", device)

    args = checkpoint["args"]
    vocab = checkpoint["vocab"]

    model = ImageCaptionModel(
        vocab_size=len(vocab),
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab, args



# ------------------------------------------------------------------
# Generate caption for an image
# ------------------------------------------------------------------
def generate_caption(model, vocab, image, device, max_len=25, greedy=False):
    transform = default_transform(img_size=224)
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        caption_list = model.generate(
            image_tensor,
            vocab,
            max_len=max_len,
            device=device,
            greedy=greedy,
            beam_width=5,
        )

    return " ".join(caption_list)

# ------------------------------------------------------------------
# Main UI
# ------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.info(f"Using device: **{device.type.upper()}**")

    st.sidebar.header("📦 Model Checkpoint")
    uploaded_ckpt = st.sidebar.file_uploader(
        "Upload trained checkpoint (.pt)",
        type=["pt", "pth"],
         help="Upload the new checkpoint from checkpoints_new folder."
    )

    model = None
    vocab = None

    if uploaded_ckpt is not None:
        try:
            model, vocab, args = load_checkpoint_model(
                uploaded_ckpt.read(), device
            )
            st.sidebar.success("✅ Model loaded successfully!")
            st.sidebar.write(f"Vocab size: {len(vocab)}")
            st.sidebar.write(f"Embed size: {args.embed_size}")
            st.sidebar.write(f"Hidden size: {args.hidden_size}")
        except Exception as e:
            st.sidebar.error(f"❌ Failed to load model: {e}")
            return
    else:
        st.sidebar.warning("⚠️ Please upload a model checkpoint to proceed.")
        return

    st.header("📤 Upload Image")
    uploaded_image = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png"],
        help="Upload an image to generate its caption"
    )

    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if st.button("🔮 Generate Caption", type="primary"):
            with st.spinner("Generating caption..."):
                try:
                    caption = generate_caption(
                        model, vocab, image, device,
                        max_len=25, greedy=False
                    )
                    st.success("✅ Caption generated!")
                    st.markdown(f"### 📝 Caption:")
                    st.markdown(f"> {caption}")
                except Exception as e:
                    st.error(f"❌ Error generating caption: {e}")


if __name__ == "__main__":
    main()