import os
import cv2

BASE_DIR = "data/raw/montgomery/masks"

LEFT_DIR = os.path.join(BASE_DIR, "leftMask")
RIGHT_DIR = os.path.join(BASE_DIR, "rightMask")

OUTPUT_DIR = "data/raw/montgomery/masks_combined"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def combine_masks():
    files = os.listdir(LEFT_DIR)

    print(f"Found {len(files)} mask files")

    count = 0

    for file in files:

        left_path = os.path.join(LEFT_DIR, file)
        right_path = os.path.join(RIGHT_DIR, file)

        if not os.path.exists(right_path):
            print(f"Skipping (no right mask): {file}")
            continue

        left = cv2.imread(left_path, 0)
        right = cv2.imread(right_path, 0)

        if left is None or right is None:
            print(f"Skipping (read error): {file}")
            continue

        # Combine left + right lung
        combined = cv2.bitwise_or(left, right)

        # Clean binary mask
        combined = (combined > 127).astype("uint8") * 255

        save_path = os.path.join(OUTPUT_DIR, file)
        cv2.imwrite(save_path, combined)

        count += 1

    print(f"Combined {count} masks successfully")


if __name__ == "__main__":
    combine_masks()