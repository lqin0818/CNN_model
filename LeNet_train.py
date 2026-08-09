import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim # optimizer
from LeNet import LeNet
import matplotlib.pyplot as plt
import numpy as np

'''Download CIFAR10 dataset'''
# transforms.Compose() combines multiple transform functions
# transforms.ToTensor() converts an Image object to a Tensor; transforms.Normalize() standardizes the tensor)
transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
# Create training set: download CIFAR10 training dataset, set download to True to auto-download when running;
# if you already have the dataset, set download to False
trainset = torchvision.datasets.CIFAR10(root='../data', train=True,download=True, transform=transform)
# Use DataLoader to create a dataset generator; shuffle controls whether to shuffle data, batch_size is samples per iteration
# num_workers is number of processes for data loading; 0 means no multi-processing
trainloader = torch.utils.data.DataLoader(trainset, batch_size=4,shuffle=True, num_workers=0)

# Similarly, create test set
testset = torchvision.datasets.CIFAR10(root='../data', train=False,download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=4,shuffle=True, num_workers=0)

# Randomly read 4 images from the training set and display them
classes = ('plane', 'car', 'bird', 'cat','deer', 'dog', 'frog', 'horse', 'ship', 'truck')

def img_show(image):

    # Images in the dataset have been standardized by transforms.Normalize() with: output = (input-0.5)/0.5
    # We need to reverse the standardization; the unnormalize expression is: input = output*0.5 + 0.5
    image = image / 2 + 0.5
    # Convert image tensor to numpy array for display
    image_np = image.numpy()
    # In PyTorch the image axis order is [channel, height, width]; need to change to [height, width, channel]
    # Use np.transpose() to change the axis order of the multi-dimensional array
    plt.imshow(np.transpose(image_np, (1, 2, 0)))
    plt.show()
    plt.savefig('samples.png')

# Randomly get some training images
# next() returns the next item from the iterator
# next() is used with iter() to create the iterator
dataiter = iter(trainloader)
images, labels = next(dataiter)

# Display images
# torchvision.utils.make_grid() concatenates multiple images
img_show(torchvision.utils.make_grid(images))

# Print labels
# str.join(sequence): joins elements in a sequence into a string with specified character str. Here str is ',' comma
print(', '.join(classes[labels[j]] for j in range(4)))

"""Next, proceed with model training"""
# Use GPU if available, otherwise use CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

if __name__ =='__main__':
    # Create LeNet instance and move the model to the specified GPU or CPU
    model = LeNet().to(device)

    # Use cross-entropy loss function
    loss_function = nn.CrossEntropyLoss()
    # Optimizer is Adam, learning rate set to 0.001
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # Iterate for 20 epochs
    for epoch in range(20):
        # Initialize loss to 0
        running_loss = 0.0
        # For an iterable/traversable object (like list, string), enumerate composes an index sequence, allowing simultaneous access to index and value
        # enumerate is mostly used for counting in for loops; it is a built-in Python function, start is the starting index value
        for i, data in enumerate(trainloader):
            # Get training data
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)  # Move data and labels to GPU/CPU

            # Clear weight parameter gradients
            optimizer.zero_grad()

            # Forward and backward propagation
            # Call the model above for forward inference
            outputs = model(inputs)
            # Loss function calculates the difference between CNN output and original value
            loss = loss_function(outputs, labels)
            # Call PyTorch's automatic backward propagation function to auto-generate gradients
            loss.backward()
            # Execute the optimizer to propagate gradients back to each network layer
            optimizer.step()

            # Display loss value
            # item() method converts each key-value pair into a tuple and returns them in a list
            running_loss += loss.item()
            # print every 2500 mini-batches
            if i % 2500 == 2499:
                print('epoch%d, iteration%5d, loss: %.3f' % (epoch + 1, i + 1, running_loss / 2500))
                running_loss = 0.0

    print('Finished Training')

'''Model testing'''
correct = 0
total = 0
# with is a context manager; with torch.no_grad() means gradients won't be computed and no backward propagation, saving memory
with torch.no_grad():
    for data in testloader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        # torch.max(outputs.data, 1) returns the maximum element and its index from each row of outputs
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print('Accuracy of the network on the 10000 test images: %d %%' % (100 * correct / total))

# Output accuracy for each class
#class_correct=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
class_correct = list(0. for i in range(10))

#class_total=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
class_total = list(0. for i in range(10))

with torch.no_grad():
    for data in testloader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        # outputs dimension is: 4*10
        outputs = model(images)
        # torch.max(outputs, 1) returns the maximum element and its index from each row of outputs
        # predicted dimension is: 4*1
        _, predicted = torch.max(outputs, 1)
        # c dimension: 4; compare predictions with actual labels and reduce dimensions
        c = (predicted == labels).squeeze()
        for i in range(4):
            label = labels[i]
            class_correct[label] += c[i].item()
            class_total[label] += 1
for i in range(10):
    print('Accuracy of %5s : %2d %%' % (classes[i], 100 * class_correct[i] / class_total[i]))

# Save weights and parameters
save_path = 'LeNet.pth'
torch.save(model.state_dict(), save_path)
