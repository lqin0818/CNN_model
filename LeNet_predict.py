import torch
import torchvision.transforms as transforms
from PIL import Image
from CNN_model.LeNet import LeNet

transform = transforms.Compose(
    [transforms.Resize((32, 32)),
     transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)

classes = ('plane', 'car', 'bird', 'cat','deer', 'dog', 'frog', 'horse', 'ship', 'truck')

model = LeNet()
model.load_state_dict(torch.load('LeNet.pth'))

image = Image.open('../images/predict_1.jpg')
image = transform(image)  # [C, H, W]
# PyTorch networks expect input format [batch, channel, height, width], so we add a dimension here
image = torch.unsqueeze(image, dim=0)  # [N, C, H, W]

with torch.no_grad():
    outputs = model(image)
    predict = torch.max(outputs, dim=1)[1].data.numpy() # the index corresponds to the class in classes
print(classes[int(predict)])

# Print the tensor prediction results directly
with torch.no_grad():
    outputs = model(image)
    predict = torch.softmax(outputs,dim=1) # [batch, channel, height, width], no need to process batch here
print(predict)


