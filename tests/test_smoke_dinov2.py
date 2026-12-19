import time
import torch
import timm

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device detected: {device}")

    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    ).to(device)
    model.eval()

    dummy_img = torch.randn(1, 3, 224, 224, device=device)

    start = time.perf_counter()
    with torch.inference_mode():
        emb = model(dummy_img)
    elapsed_ms = (time.perf_counter() - start) * 1000

    assert emb.shape == (1, 384), f"Shape inattendue : {emb.shape}"
    print(f"OK ! Embedding extrait : {tuple(emb.shape)} en {elapsed_ms:.0f} ms")

if __name__ == "__main__":
    main()