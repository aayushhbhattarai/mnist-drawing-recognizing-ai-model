import torch
from torchvision import datasets, transforms 
from torch.utils.data import DataLoader

#now translating raw images to machine readable

trans = transforms.ToTensor()

train_data = datasets.MNIST(root = "data", train = True, download = True, transform = trans)
test_data = datasets.MNIST(root="data", train = False, download = True, transform = trans)

train_loader = DataLoader (train_data, batch_size= 64, shuffle= True)
test_loader = DataLoader (test_data, batch_size= 64, shuffle= False)

print(len(train_data))

image, label = train_data[0]
print(label, image.shape)