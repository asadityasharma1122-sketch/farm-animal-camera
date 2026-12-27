import sys
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

def main(image_path):
    saved = torch.load("final_model.pt", map_location="cpu")
    model = mobilenet_v3_small()
    model.classifier = nn.Linear(576, len(saved["classes"]))
    model.load_state_dict(saved["weights"])
    model.eval()

    prep = transforms.Compose([transforms.Resize((128, 128)), transforms.PILToTensor()])
    x = prep(Image.open(image_path).convert("RGB")).unsqueeze(0).float() / 255
    with torch.no_grad():
        conf, idx = model((x - 0.5) / 0.5).softmax(1).max(1)

    familiar = conf.item() >= saved["threshold"]
    print("Class:     ", saved["classes"][idx.item()] if familiar else "unfamiliar")
    print("Confidence:", round(conf.item(), 3))
    print("Decision:  ", "skip" if familiar else "record")

if __name__ == "__main__":
    main(sys.argv[1])
