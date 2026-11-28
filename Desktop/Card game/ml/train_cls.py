import os, glob, cv2, numpy as np, json, random
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision, torchvision.transforms as T
from PIL import Image

random.seed(0); np.random.seed(0); torch.manual_seed(0)
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'

CARDS = ["2C","2D","2H","2S","3C","3D","3H","3S","4C","4D","4H","4S","5C","5D","5H","5S",
         "6C","6D","6H","6S","7D","7H","7S","8C","8D","8S","9C","9D","9H","9S",
         "10C","10D","10H","10S","JC","JD","JH","JS","QC","QD","QH","QS","KC","KD","KH","KS","AC","AD","AH","AS"]
# NOTE: 7C and 8H intentionally absent from cream labels; we add from full separately
IDX = {c:i for i,c in enumerate(CARDS)}
NC = len(CARDS)

# --- build cream crop list from labeled dataset ---
def load_cream(split):
    X=[]
    for p in sorted(glob.glob(f'/tmp/deckyolo2/images/{split}/*.jpg')):
        im=cv2.imread(p)
        if im is None: continue
        h,w=im.shape[:2]
        lb=p.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
        if not os.path.exists(lb): continue
        for line in open(lb):
            c,x,y,bw,bh=line.split(); c=int(c); x,y,bw,bh=map(float,(x,y,bw,bh))
            x1=int(max(0,(x-bw/2)*w)); y1=int(max(0,(y-bh/2)*h)); x2=int(min(w,(x+bw/2)*w)); y2=int(min(h,(y+bh/2)*h))
            if x2-x1<25 or y2-y1<35: continue
            X.append((im[y1:y2,x1:x2], c))
    return X

# --- full segment reps with confident labels (Modiano deck) ---
FULL_LABELS = {1:'2H',2:'2S',3:'2C',4:'2D',5:'3H',6:'3S',7:'3C',8:'3D',9:'4H',10:'4S',
 11:'4C',12:'4D',13:'5H',14:'5S',15:'5C',16:'5D',17:'6H',18:'6S',19:'6C',20:'6D',
 21:'7H',22:'7S',23:'7C',24:'7D',25:'8S',26:'8C',27:'8D',29:'9H',30:'10C',31:'10S',
 32:'10H',35:'10D',36:'JH',37:'JS',38:'JC',39:'JD',40:'QH',41:'QS',42:'QD',43:'QC',
 44:'KD',45:'KS',46:'KC',47:'KH',48:'AC',49:'AD',50:'AH',51:'AS'}
def load_full():
    X=[]
    for i,lab in FULL_LABELS.items():
        p=f'/tmp/segcards/s{i:02d}.jpg'
        im=cv2.imread(p)
        if im is None: continue
        code = IDX.get(lab)
        if code is None:
            # extend mapping for 7C/8H if present
            if lab not in CARDS: 
                CARDS.append(lab); IDX[lab]=len(CARDS)-1
            code=IDX[lab]
        X.append((im, code))
    return X

class Aug:
    def __init__(self, train=True):
        self.train=train
        self.geo=T.Compose([
            T.RandomResizedCrop((160,208), scale=(0.45,1.0), ratio=(0.65,1.45)),
            T.RandomRotation(22, fill=(120,120,120)),
            T.RandomPerspective(0.25, fill=(120,120,120)),
        ])
        self.col=T.Compose([
            T.ColorJitter(0.6,0.6,0.6,0.06),
            T.RandomGrayscale(0.08),
            T.GaussianBlur(3,(0.1,1.6)),
            T.ToTensor(),
        ])
    def __call__(self, im):
        im=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        if self.train:
            im=self.geo(im); x=self.col(im)
            r=np.random.rand()
            if r<0.75:
                g=np.random.uniform(0.30,1.6); x=torch.clamp(x,1e-4,1.0)**g
            if r>0.85:
                arr=(x.permute(1,2,0).numpy()*255).astype(np.uint8)
                lab=cv2.cvtColor(arr,cv2.COLOR_RGB2LAB); l,a,b=cv2.split(lab)
                l=cv2.createCLAHE(3.0,(8,8)).apply(l)
                arr=cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2RGB)
                x=torch.from_numpy(arr).permute(2,0,1).float()/255.0
            if np.random.rand()<0.25:  # random erase to mimic partial view / thumb
                _,H,W=x.shape; eh=int(H*np.random.uniform(0.15,0.4)); ew=int(W*np.random.uniform(0.15,0.5))
                y0=np.random.randint(0,max(1,H-eh)); x0=np.random.randint(0,max(1,W-ew))
                x[:,y0:y0+eh,x0:x0+ew]=x.mean()
        else:
            im=im.resize((208,160))
            x=T.functional.to_tensor(im)
        return T.functional.normalize(x,[0.485,0.456,0.406],[0.229,0.224,0.225])

class DS(Dataset):
    def __init__(self, items, train):
        self.items=items; self.aug=Aug(train)
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        im,c=self.items[i]; return self.aug(im), c

tr = load_cream('train') + load_full()
va = load_cream('val')
# remap cream class codes are already CARDS indices; full added 7C/8H possibly appended
print('classes',NC,'->',len(CARDS),'train',len(tr),'val',len(va))

counts=np.bincount([c for _,c in tr], minlength=len(CARDS)).astype(float)
w=np.array([1.0/counts[c] if counts[c]>0 else 0 for _,c in tr])
sampler=WeightedRandomSampler(w, num_samples=len(tr)*8, replacement=True)

dl=DataLoader(DS(tr,True),batch_size=32,sampler=sampler,num_workers=0)
vdl=DataLoader(DS(va,False),batch_size=32,shuffle=False)

model=torchvision.models.resnet18(weights='IMAGENET1K_V1')
model.fc=nn.Linear(model.fc.in_features,len(CARDS))
model=model.to(DEV)
opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
lossf=nn.CrossEntropyLoss(label_smoothing=0.05)

best=0.0
for ep in range(30):
    model.train(); tl=0; n=0
    for x,y in dl:
        x,y=x.to(DEV),y.to(DEV)
        opt.zero_grad(); out=model(x); loss=lossf(out,y); loss.backward(); opt.step()
        tl+=loss.item()*x.size(0); n+=x.size(0)
    sched.step()
    model.eval(); correct=0; tot=0
    with torch.no_grad():
        for x,y in vdl:
            x,y=x.to(DEV),y.to(DEV); p=model(x).argmax(1); correct+=(p==y).sum().item(); tot+=y.size(0)
    acc=correct/max(1,tot)
    print(f'ep{ep:02d} loss {tl/n:.3f} val {acc:.3f}', flush=True)
    if acc>=best:
        best=acc; torch.save({'sd':model.state_dict(),'names':CARDS}, '/tmp/cls_best.pt')
print('BEST val',best)
