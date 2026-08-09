import torch
import torch.nn as nn
import torch.nn.functional as F

# Use GPU if available, otherwise use CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class LeNet(nn.Module):
    def __init__(self):
        # Use super to call the parent class's __init__() to initialize LeNet
        super(LeNet,self).__init__()
        # Build each network layer and store them in LeNet's Module attributes
        # Convolutional layer 1: input channels=3, output channels=6, kernel size=5*5, stride=1; 6 is the output dimension, i.e. number of kernels
        # conv1 and fully connected layer fc1 are also subclasses of Module; their Module attributes are typically empty (no further submodules),
        # while parameters store the weights and related attributes
        # nn.Conv2d() merely instantiates a convolutional layer; assigning it to self.conv1 adds it to LeNet's Module attributes
        self.conv1 = nn.Conv2d(in_channels=3,out_channels=6,kernel_size=5,stride=1)
        # Pooling layer 1: max pooling, window size=2*2, stride=2
        self.pool1 = nn.MaxPool2d(kernel_size=2,stride=2)
        # Convolutional layer 2: input channels=6, output channels=16, kernel size=5*5, stride=1; 16 is the output dimension, i.e. number of kernels
        self.conv2 = nn.Conv2d(in_channels=6,out_channels=16,kernel_size=5,stride=1)
        # Pooling layer 2: max pooling, window size=2*2, stride=2
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # Fully connected layer 1: input feature dimension=16*5*5, output feature dimension=120
        self.fc1 = nn.Linear(16*5*5,120)
        # Fully connected layer 2: input feature dimension=120, output feature dimension=84
        self.fc2 = nn.Linear(120,84)
        # Fully connected layer 3: input feature dimension=84, output feature dimension=10
        self.fc3 = nn.Linear(84,10)

    # Write the forward function according to each layer's network structure, i.e. define how forward propagation works
    def forward(self,x):
        x = F.sigmoid(self.conv1(x))  # input (3, 32, 32), output (6, 28, 28)
        x = self.pool1(x)  # output (6, 14, 14)
        x = F.sigmoid(self.conv2(x))  # output (16, 10, 10)
        x = self.pool2(x)  # output (16, 5, 5)
        x = x.view(-1, 16 * 5 * 5)  # output (400) vector
        x = F.sigmoid(self.fc1(x))  # output (120) vector
        x = F.sigmoid(self.fc2(x))  # output (84) vector
        x = self.fc3(x)  # output (10) vector
        return x

if __name__ =='__main__':
    # Create a LeNet instance
    net=LeNet()
    # Move the model to the specified GPU or CPU
    net=net.to(device)
    # View the network structure
    total_params = sum(p.numel() for p in net.parameters())
    print("Viewing LeNet-5 model structure")
    print(net)
    print(f"Model parameters: {total_params}")


