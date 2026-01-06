import torch
import timm
from PIL import Image
import requests
from io import BytesIO
from torchvision import transforms

model = timm.create_model('mobileone_s0', pretrained=True)
model.eval()

from PIL import Image
img_path = "FarewellDeltaforce.png"
img = Image.open(img_path).convert('RGB')
img.save("test_input.png")
preprocess = timm.data.create_transform(**timm.data.resolve_data_config(model.pretrained_cfg))
input_tensor = preprocess(img).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5_prob, top5_catid = torch.topk(probabilities, 5)

imagenet_classes = timm.data.IMAGENET_INCEPTION_MEAN
classes_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
classes = requests.get(classes_url).text.splitlines()

print("MobileOne-S0 (Apple官方权重) 推理结果 Top5如下")
for i in range(5):
    print(f"{classes[top5_catid[i]]}: {top5_prob[i].item():.4f}")

print("\n图片保存为 test_dog.jpg，复现已完成")