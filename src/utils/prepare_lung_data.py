import os
import cv2

OUT_IMG = "data/lung_seg/images"
OUT_MASK = "data/lung_seg/masks"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)


def process_folder(img_dir, mask_dir, prefix):
    files = os.listdir(img_dir)

    for i, f in enumerate(files):
        img_path = os.path.join(img_dir, f)
        mask_path = os.path.join(mask_dir, f)

        if not os.path.exists(mask_path):
            continue

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)

        if img is None or mask is None:
            continue

        img = cv2.resize(img, (224, 224))
        mask = cv2.resize(mask, (224, 224))

        mask = (mask > 127).astype("uint8") * 255

        name = f"{prefix}_{i}.png"

        cv2.imwrite(os.path.join(OUT_IMG, name), img)
        cv2.imwrite(os.path.join(OUT_MASK, name), mask)


# -------- Montgomery (USE COMBINED MASKS) --------
process_folder(
    "data/raw/montgomery/images",
    "data/raw/montgomery/masks_combined",
    "mont"
)

# -------- JSRT --------
process_folder(
    "data/raw/jsrt/images",
    "data/raw/jsrt/masks",
    "jsrt"
)

print("MERGE DONE")