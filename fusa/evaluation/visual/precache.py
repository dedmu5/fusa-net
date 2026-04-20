import sys
import logging
try:
    import open_clip
    import timm
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        VisionEncoderDecoderModel,
        CLIPImageProcessor,
        CLIPVisionModel,
    )
    from huggingface_hub import hf_hub_download
except ImportError:
    print("Error: Missing dependencies. Make sure you are in the correct environment.")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    print("--- Iniciando pre-cache de modelos ---")
    print("Esto puede tardar varios minutos...")

    checkpoints = {
        "clip_model": "openai/clip-vit-base-patch32",
        "clip_processor": "openai/clip-vit-base-patch32",
        "dit_model": "microsoft/dit-base",
        "dit_processor": "microsoft/dit-base",
        "convnext_processor": "facebook/convnext-base-224-22k",
        "trocr_model": "microsoft/trocr-base-handwritten",
        "trocr_processor": "microsoft/trocr-base-handwritten",
        "dinov2_model": "facebook/dinov2-large",
        "dinov2_processor": "facebook/dinov2-large",
        "clip_base_patch16_model": "openai/clip-vit-base-patch16",
        "clip_base_patch16_processor": "openai/clip-vit-base-patch16",
    }

    for name, path in checkpoints.items():
        try:
            print(f"Descargando: {name} ({path})...")
            if "processor" in name:
                AutoImageProcessor.from_pretrained(path, resume_download=True)
            elif "clip_model" in name or "clip_base_patch16_model" in name:
                CLIPVisionModel.from_pretrained(path, resume_download=True)
            elif "trocr_model" in name:
                VisionEncoderDecoderModel.from_pretrained(path, resume_download=True)
            else:
                AutoModel.from_pretrained(path, resume_download=True)
            print(f"Listo: {name}")
        except Exception as e:
            print(f"Error descargando {name}: {e}")
            sys.exit(1)

    # --- NEW: SMT Models ---
    smt_repos = [
        "antoniorv6/smt-grandstaff",
        "antoniorv6/smt-camera-grandstaff"
    ]
    for repo in smt_repos:
        try:
            print(f"Descargando SMT weights: {repo}...")
            # Try safetensors first
            try:
                hf_hub_download(repo_id=repo, filename="model.safetensors")
            except:
                hf_hub_download(repo_id=repo, filename="pytorch_model.bin")
            print(f"Listo: {repo}")
        except Exception as e:
            print(f"Error descargando SMT {repo}: {e}")

    # --- Existing Timms/OpenClip ---
    try:
        timm_model = "convnext_base.fb_in22k"
        print(f"Descargando: Timm model ({timm_model})...")
        timm.create_model(timm_model, pretrained=True)
        print(f"Listo: {timm_model}")
    except Exception as e:
        print(f"Error descargando {timm_model}: {e}")
        sys.exit(1)

    try:
        openclip_model = 'ViT-L-14'
        openclip_pretrained = 'laion2b_s32b_b82k'
        print(f"Descargando: OpenCLIP model ({openclip_model} / {openclip_pretrained})...")
        open_clip.create_model_and_transforms(openclip_model, pretrained=openclip_pretrained)
        print(f"Listo: {openclip_model}")
    except Exception as e:
        print(f"Error descargando {openclip_model}: {e}")
        sys.exit(1)

    print("--- Pre-cache de todos los modelos completado. ---")

if __name__ == "__main__":
    main()