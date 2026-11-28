import os, glob, cv2, numpy as np, random
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision, torchvision.transforms as T
from PIL import Image

random.seed(0); np.random.seed(0); torch.manual_seed(0)
DEV='mps' if torch.backends.mps.is_available() else 'cpu'
CARDS=["2C","2D","2H","2S","3C","3D","3H","3S","4C","4D","4H","4S","5C","5D","5H","5S","6C","6D","6H","6S","7D","7H","7S","8C","8D","8S","9C","9D","9H","9S","10C","10D","10H","10S","JC","JD","JH","JS","QC","QD","QH","QS","KC","KD","KH","KS","AC","AD","AH","AS"]
NC=len(CARDS)

def center_index(card, corner='tl'):
    ch,cw=card.shape[:2]
    if corner=='tl': r=card[0:int(ch*0.52),0:int(cw*0.5)]
    elif corner=='bl': r=card[int(ch*0.48):ch,0:int(cw*0.5)]
    elif corner=='tr': r=card[0:int(ch*0.52),int(cw*0.5):cw]
    else: r=card[int(ch*0.48):ch,int(cw*0.5):cw]
    if r.size==0: return np.full((112,112,3),200,np.uint8)
    g=cv2.cvtColor(r,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(r,cv2.COLOR_BGR2HSV)
    _,dark=cv2.threshold(g,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    sat=(hsv[:,:,1]>90).astype(np.uint8)*255
    m=cv2.bitwise_or(dark,sat); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    ys,xs=np.where(m>0)
    if len(xs)<8: return cv2.resize(r,(112,112))
    x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
    cx,cy=(x0+x1)/2,(y0+y1)/2; s=max(x1-x0,y1-y0)*1.6+10
    X0=int(cx-s/2);Y0=int(cy-s/2)
    top=max(0,-Y0);left=max(0,-X0);bot=max(0,Y0+int(s)-r.shape[0]);right=max(0,X0+int(s)-r.shape[1])
    r2=cv2.copyMakeBorder(r,top,bot,left,right,cv2.BORDER_CONSTANT,value=(205,205,205))
    X0+=left;Y0+=top
    crop=r2[Y0:Y0+int(s),X0:X0+int(s)]
    if crop.size==0: crop=r
    return cv2.resize(crop,(112,112))

def cream_items(split):
    items=[]
    for p in sorted(glob.glob(f'/tmp/deckyolo2/images/{split}/*.jpg')):
        im=cv2.imread(p)
        if im is None: continue
        h,w=im.shape[:2]; lb=p.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
        if not os.path.exists(lb): continue
        for line in open(lb):
            c,x,y,bw,bh=line.split(); c=int(c); x,y,bw,bh=map(float,(x,y,bw,bh))
            x1=int(max(0,(x-bw/2)*w));y1=int(max(0,(y-bh/2)*h));x2=int(min(w,(x+bw/2)*w));y2=int(min(h,(y+bh/2)*h))
            if x2-x1<25 or y2-y1<35: continue
            items.append((center_index(im[y1:y2,x1:x2],'tl'), c))
    return items

class Aug:
    def __init__(self,train):
        self.train=train
    def __call__(self,im):
        im=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        if self.train:
            im=T.RandomResizedCrop(112,scale=(0.5,1.0),ratio=(0.8,1.25))(im)
            im=T.RandomRotation(30,fill=(205,205,205))(im)
            im=T.RandomPerspective(0.25,fill=(205,205,205))(im)
            arr=np.array(im)
            if np.random.rand()<0.6:  # simulate low-res camera
                s=np.random.randint(36,80); arr=cv2.resize(cv2.resize(arr,(s,s)),(112,112))
            im=Image.fromarray(arr)
            im=T.ColorJitter(0.6,0.6,0.6,0.05)(im)
            if np.random.rand()<0.1: im=T.functional.to_grayscale(im,num_output_channels=3)
            im=T.GaussianBlur(3,(0.1,1.6))(im)
        else:
            im=im.resize((112,112))
        x=T.functional.to_tensor(im)
        if self.train:
            if np.random.rand()<0.8:
                g=np.random.uniform(0.30,1.7); x=torch.clamp(x,1e-4,1.0)**g
            if np.random.rand()<0.2:
                x=torch.clamp(x+torch.randn_like(x)*0.05,0,1)
        return T.functional.normalize(x,[0.485,0.456,0.406],[0.229,0.224,0.225])

class DS(Dataset):
    def __init__(self,items,train): self.items=items; self.aug=Aug(train)
    def __len__(self): return len(self.items)
    def __getitem__(self,i): im,c=self.items[i]; return self.aug(im),c

tr=cream_items('train'); va=cream_items('val')
print('train',len(tr),'val',len(va))
counts=np.bincount([c for _,c in tr],minlength=NC).astype(float)
w=np.array([1.0/counts[c] for _,c in tr])
sampler=WeightedRandomSampler(w,num_samples=len(tr)*20,replacement=True)
dl=DataLoader(DS(tr,True),batch_size=48,sampler=sampler,num_workers=0)
vdl=DataLoader(DS(va,False),batch_size=48,shuffle=False)

model=torchvision.models.resnet18(weights='IMAGENET1K_V1')
model.fc=nn.Linear(model.fc.in_features,NC); model=model.to(DEV)
opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40)
lossf=nn.CrossEntropyLoss(label_smoothing=0.05)
best=0.0
for ep in range(40):
    model.train(); tl=0;n=0
    for x,y in dl:
        x,y=x.to(DEV),y.to(DEV); opt.zero_grad(); o=model(x); l=lossf(o,y); l.backward(); opt.step()
        tl+=l.item()*x.size(0); n+=x.size(0)
    sched.step()
    model.eval(); cor=0;tot=0
    with torch.no_grad():
        for x,y in vdl:
            x,y=x.to(DEV),y.to(DEV); cor+=(model(x).argmax(1)==y).sum().item(); tot+=y.size(0)
    acc=cor/max(1,tot); print(f'ep{ep:02d} loss {tl/n:.3f} val {acc:.3f}',flush=True)
    if acc>=best:
        best=acc; torch.save({'sd':model.state_dict(),'names':CARDS},'/tmp/idx_best.pt')
print('BEST',best)
