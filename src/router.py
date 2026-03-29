from src.pipeline.xray_explain import XrayExplain
from src.pipeline.skin_explain import SkinExplain


class MedicalRouter:

    def __init__(self):
        self.xray_model = XrayExplain("outputs/models/checkpoint.pth")
        self.skin_model = SkinExplain("outputs/models/skin_model.pth")

    def route(self, image_path, modality="xray"):

        if modality == "xray":
            return self.xray_model.run(image_path)

        elif modality == "skin":
            return self.skin_model.run(image_path)

        return {"error": "Unsupported modality"}