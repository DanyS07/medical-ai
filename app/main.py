import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.router import MedicalRouter


def main():
    router = MedicalRouter()

    image_path = "data/xray/images/00000001_000.png"

    result = router.route(image_path, modality="xray")

    print("\n--- FINAL OUTPUT ---")
    for k, v in result.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()