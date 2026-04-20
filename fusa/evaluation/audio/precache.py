import sys
import logging
try:
    from transformers import (
        Wav2Vec2Model, 
        Wav2Vec2Processor, 
        AutoModel, 
        AutoProcessor
    )
    from muq import MuQ
    import torchaudio
except ImportError as e:
    print(f"Error: Missing dependencies: {e}")
    print("Make sure you are in the correct environment with all required libraries installed.")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    print("="*80)
    print("--- Pre-caching audio models ---")
    print("="*80)
    print("This may take several minutes depending on your connection...")
    print()

    try:
        print("[1/5] Downloading: MuQ (OpenMuQ/MuQ-large-msd-iter)...")
        MuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter")
        print(" OK: MuQ")
    except Exception as e:
        print(f" FAILED: MuQ: {e}")
        sys.exit(1)

    try:
        print("[2/5] Downloading: MERT (m-a-p/MERT-v1-330M)...")
        AutoModel.from_pretrained("m-a-p/MERT-v1-330M", resume_download=True, trust_remote_code=True)
        AutoProcessor.from_pretrained("m-a-p/MERT-v1-330M", resume_download=True, trust_remote_code=True)
        print(" OK: MERT")
    except Exception as e:
        print(f" FAILED: MERT: {e}")
        sys.exit(1)

    try:
        print("[3/5] Downloading: Demucs (HDEMUCS_HIGH_MUSDB_PLUS)...")
        bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
        model = bundle.get_model()
        print(" OK: Demucs")
    except Exception as e:
        print(f" FAILED: Demucs: {e}")
        sys.exit(1)

    try:
        print("[4/5] Downloading: Audio-MAE (hance-ai/audiomae)...")
        
        AutoModel.from_pretrained("hance-ai/audiomae", resume_download=True, trust_remote_code=True)
        print(" OK: Audio-MAE")
    except Exception as e:
        print(f" FAILED: Audio-MAE: {e}")
        sys.exit(1)

    try:
        print("[5/5] Downloading: Wav2Vec 2.0 (facebook/wav2vec2-base)...")
        Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", resume_download=True)
        Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base", resume_download=True)
        print(" OK: Wav2Vec 2.0")
    except Exception as e:
        print(f" FAILED: Wav2Vec 2.0: {e}")
        sys.exit(1)

    print()
    print("="*80)
    print("--- All audio models pre-cached successfully. ---")
    print("="*80)

if __name__ == "__main__":
    main()