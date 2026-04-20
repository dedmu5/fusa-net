import logging
from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image

logger = logging.getLogger(__name__)

class FusaImageDataset(Dataset):
    """
    Lightweight dataset that loads score images from the features list.
    Maps an integer index to an image file path and its base name.
    """
    def __init__(self, data_root: Path, features_df: pd.DataFrame):
        self.data_root = data_root
        self.images_dir = self.data_root / "images"
        
        
        self.samples = features_df["output_base_name"].dropna().unique().tolist()
        if not self.samples:
            raise ValueError("Features DataFrame is empty (all rows may have been filtered out).")
        
        self.base_name_to_idx = {name: i for i, name in enumerate(self.samples)}
        
        logger.info(f"Image Dataset: initialized with {len(self.samples)} unique images (pre-filtered).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        base_name = self.samples[idx]
        image_path = self.images_dir / f"{base_name}.png"
        try:
            image = Image.open(image_path).convert("RGB")
            return {"image": image, "base_name": base_name}
        except Exception as e:
            logger.error(
                f"CRITICAL ERROR: Failed to load image {image_path} "
                f"after passing the verification filter. Error: {e}"
            )
            return None