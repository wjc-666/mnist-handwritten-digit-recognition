import gzip
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

train_img=r"F:\pycharm\pic\data\MNIST\raw\train-images-idx3-ubyte.gz"
train_lab=r"F:\pycharm\pic\data\MNIST\raw\train-labels-idx1-ubyte.gz"
test_img=r"F:\pycharm\pic\data\MNIST\raw\t10k-images-idx3-ubyte.gz"
test_lab=r"F:\pycharm\pic\data\MNIST\raw\t10k-labels-idx1-ubyte.gz"

class Fansen(Dataset):
    def __init__(self,img_fil,lab_fil):
        with gzip.open(img_fil,"rb") as im:
            im.read(4)
            num=int.from_bytes(im.read(4),byteorder="big")
            h=int.from_bytes(im.read(4),byteorder="big")
            w=int.from_bytes(im.read(4),byteorder="big")
            img_arr=np.frombuffer(im.read(),dtype=np.uint8)
            self.images=img_arr.reshape(num,1,h,w)/255.0

        with gzip.open(lab_fil,"rb") as la:
            la.read(8)
            self.labels=np.frombuffer(la.read(),dtype=np.uint8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        img_tensor=torch.tensor(self.images[index],dtype=torch.float32)
        label_tensor=torch.tensor(self.labels[index],dtype=torch.long)
        return img_tensor,label_tensor

train_dataset=Fansen(train_img,train_lab)
test_dataset=Fansen(test_img,test_lab)

train_loader=DataLoader(train_dataset,batch_size=64,shuffle=True)
test_loader=DataLoader(test_dataset,batch_size=64,shuffle=False)

class juanji(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,16,3,padding=1)
        self.pool=nn.MaxPool2d(2,2)
        self.conv2=nn.Conv2d(16,32,3,padding=1)
        self.fc1=nn.Linear(32*7*7,128)
        self.fc2=nn.Linear(128,10)
        self.relu=nn.ReLU()
    def forward(self,x):
        x=self.pool(self.relu(self.conv1(x)))
        x=self.pool(self.relu(self.conv2(x)))
        x=x.view(-1,32*7*7)
        x=self.relu(self.fc1(x))
        x=self.fc2(x)
        return x

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=juanji().to(device)

loss_fuc=nn.CrossEntropyLoss()
opti=optim.Adam(model.parameters(),lr=1e-3)
num=25

for ci in range(num):
    model.train()
    train_loss=0.0
    for imgs,labels in train_loader:
        imgs,labels=imgs.to(device),labels.to(device)
        opti.zero_grad()
        pred=model(imgs)
        loss=loss_fuc(pred,labels)
        loss.backward()
        opti.step()
        train_loss+=loss.item()
    model.eval()
    correct=0
    total=0
    with torch.no_grad():
        for imgs,labels in test_loader:
            imgs,labels=imgs.to(device),labels.to(device)
            out=model(imgs)
            predict=torch.argmax(out,dim=1)
            total+=labels.size(0)
            correct+=(predict==labels).sum().item()

    acc=correct/total
    print(f"Epoch {ci+1}/{num} | Train Loss: {train_loss/len(train_loader):.4f} | Test Acc: {acc:.4f}")

torch.save(model.state_dict(),"mo")