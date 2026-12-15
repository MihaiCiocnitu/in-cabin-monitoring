from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import random   

# modality -> (outer folder, inner folder)
MODALITY_DIRS = {
    "rgb":       ("rgb", "RGB"),
    "grayscale": ("grayscale", "grayscale"),
    "depth":     ("depthmaps", "depthmaps"),
}


class SVIRODataset(Dataset):
    def __init__(self, data_root, car, split, modality="rgb",
                 transform=None, image_ids=None):
        """
        data_root: Path to the data folder
        car:       "model3" or "classa"
        split:     "train" or "test_with_labels"
        modality:  "rgb", "grayscale" or "depth"
        transform: function applied to each image (resize, normalise...)
        image_ids: optional set of imageIDs to keep (used for the train/val split)
        """
        self.transform = transform
        self.modality = modality

        outer, inner = MODALITY_DIRS[modality]
        folder = Path(data_root) / car / outer / split / inner

      
        self.samples = []
        for p in sorted(folder.rglob("*.png")):
        
            parts = p.stem.split("_")
            image_id = int(parts[3])
            label = int(parts[7])
            self.samples.append((p, label, image_id))

       
        if image_ids is not None:
            self.samples = [s for s in self.samples if s[2] in image_ids] 

    def __len__(self):
        
        return len(self.samples)

    def __getitem__(self, idx):
        
        path, label, image_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        
        return img, label



def make_splits(dataset, val_fraction=0.2, seed=42):
    """Split the scenes (imageIDs) of a dataset into train and validation sets."""



    all_ids = {s[2] for s in dataset.samples}


    all_ids = sorted(all_ids)
    random.seed(seed)
    random.shuffle(all_ids)

    
    n_train = int((1 - val_fraction) * len(all_ids))
    train_ids = set(all_ids[:n_train])
    val_ids = set(all_ids[n_train:])

    return train_ids, val_ids
        