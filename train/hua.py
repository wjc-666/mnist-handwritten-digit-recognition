import torch
import numpy as np
import cv2
from torch import nn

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
        x=x.view(-1, 32 * 7 * 7)
        x=self.relu(self.fc1(x))
        x=self.fc2(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = juanji().to(device)
model.load_state_dict(torch.load("mo", map_location=device))
model.eval()

canvas_size = 400
img = np.ones((canvas_size, canvas_size), dtype=np.uint8) * 255  # 白底
drawing = False
last_x, last_y = -1, -1

def mouse_event(event, x, y, flags, param):
    global drawing, last_x, last_y
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        last_x, last_y = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.line(img, (last_x, last_y), (x, y), 0, 15)
            last_x, last_y = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

def predict_digit():
    gray=img.copy()
    _,thresh=cv2.threshold(gray,240,255,cv2.THRESH_BINARY_INV)
    contours,_=cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)==0:
        return -1
    cut=max(contours,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(cut)
    num_img=gray[y:y+h,x:x+w]
    side=max(w,h)
    pad=side//4
    num_img=cv2.copyMakeBorder(num_img,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=255)
    pic = cv2.resize(num_img, (28, 28))
    pic = 255 - pic
    pic = pic / 255.0
    tensor_img = torch.tensor(pic, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor_img)
        pred = torch.argmax(out, dim=1).item()
    return pred

cv2.namedWindow("q=quit c=clear space=predict")
cv2.setMouseCallback("q=quit c=clear space=predict", mouse_event)

while True:
    cv2.imshow("q=quit c=clear space=predict", img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key==ord("Q"):
        break
    elif key == ord("c") or key== ord("C"):
        img[:] = 255
    elif key == ord(" "):
        res = predict_digit()
        if res==-1:
            print("没有输入")
        else:
            print(f"模型识别结果：{res}")

cv2.destroyAllWindows()