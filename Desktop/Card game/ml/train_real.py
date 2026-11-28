import os, glob, random, json, time
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'ml', 'dataset')
MODELS = os.path.join(ROOT, 'models')
RANKS = ['A','2','3','4','5','6','7','8','9','10','J','Q','K']
SUITS = ['S','H','C','D']

class CardNet(nn.Module):
    def __init__(s, nr=13, ns=4):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci,co,3,padding=1,bias=False), nn.BatchNorm2d(co), nn.ReLU(True),
                nn.Conv2d(co,co,3,padding=1,bias=False), nn.BatchNorm2d(co), nn.ReLU(True),
                nn.MaxPool2d(2))
        s.features=nn.Sequential(block(3,32),block(32,64),block(64,128),
            nn.Conv2d(128,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1))
        s.head=nn.Sequential(nn.Flatten(),nn.Linear(256,256),nn.ReLU(True),nn.Dropout(0.3))
        s.rank=nn.Linear(256,nr); s.suit=nn.Linear(256,ns)
    def forward(s,x):
        f=s.head(s.features(x)); return s.rank(f), s.suit(f)

def aug(img):
    h,w=img.shape[:2]
    ang=random.uniform(-10,10); sc=random.uniform(0.85,1.15)
    M=cv2.getRotationMatrix2D((w/2,h/2),ang,sc)
    M[0,2]+=random.uniform(-6,6); M[1,2]+=random.uniform(-4,4)
    img=cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REPLICATE)
    img=np.clip(img.astype(np.float32)*random.uniform(0.75,1.35)+random.uniform(-25,25),0,255).astype(np.uint8)
    if random.random()<0.5:
        k=random.choice([3,3,5]); img=cv2.GaussianBlur(img,(k,k),0)
    g=random.uniform(0.7,1.4)
    img=np.clip(np.power(img.astype(np.float32)/255,g)*255,0,255).astype(np.uint8)
    return img

class DS(Dataset):
    def __init__(s, items, train=True): s.items=items; s.train=train
    def __len__(s): return len(s.items)
    def __getitem__(s, idx):
        path,ri,si=s.items[idx]
        img=cv2.imread(path)
        img=cv2.resize(img,(64,64),interpolation=cv2.INTER_AREA)
        if s.train: img=aug(img)
        x=img[:,:,::-1].astype(np.float32)/255.0
        x=np.ascontiguousarray(x.transpose(2,0,1))
        return torch.from_numpy(x), torch.tensor(ri), torch.tensor(si)

def load_items():
    items=[]
    for f in glob.glob(os.path.join(DATA,'*.png')):
        base=os.path.basename(f)[:-4]
        parts=base.split('_'); lbl=parts[1]
        rank, suit = lbl[:-1], lbl[-1]
        if rank not in RANKS or suit not in SUITS: continue
        items.append((f, RANKS.index(rank), SUITS.index(suit)))
    return items

def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev='mps' if torch.backends.mps.is_available() else 'cpu'
    items=load_items()
    # stratified frame split: hold out ~20% per card
    bycard={}
    for it in items: bycard.setdefault((it[1],it[2]),[]).append(it)
    tr=[]; va=[]
    for k,v in bycard.items():
        random.shuffle(v); n=max(1,int(len(v)*0.2)); va+=v[:n]; tr+=v[n:]
    print('device',dev,'train',len(tr),'val',len(va))
    trl=DataLoader(DS(tr,True),batch_size=32,shuffle=True,drop_last=True,num_workers=0)
    val=DataLoader(DS(va,False),batch_size=64,shuffle=False,num_workers=0)
    m=CardNet().to(dev)
    ckpt=os.path.join(ROOT,'ml','_best.pt')
    if os.path.exists(ckpt):
        try:
            m.load_state_dict(torch.load(ckpt,map_location=dev)); print('init from _best.pt')
        except Exception as e: print('no init',e)
    opt=torch.optim.AdamW(m.parameters(),lr=6e-4,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=40)
    ce=nn.CrossEntropyLoss(label_smoothing=0.05)
    best=0.0
    for ep in range(1,41):
        m.train(); t0=time.time(); run=0
        for x,r,s in trl:
            x,r,s=x.to(dev),r.to(dev),s.to(dev)
            opt.zero_grad(set_to_none=True)
            orr,oss=m(x); loss=ce(orr,r)+ce(oss,s); loss.backward(); opt.step(); run+=loss.item()
        sched.step()
        m.eval(); tot=okr=oks=okb=0
        with torch.no_grad():
            for x,r,s in val:
                x,r,s=x.to(dev),r.to(dev),s.to(dev)
                orr,oss=m(x); pr=orr.argmax(1); ps=oss.argmax(1)
                okr+=(pr==r).sum().item(); oks+=(ps==s).sum().item(); okb+=((pr==r)&(ps==s)).sum().item(); tot+=x.size(0)
        acc=okb/tot
        if ep%5==0 or ep==1:
            print(f'ep{ep} loss {run/len(trl):.3f} val rank {okr/tot:.3f} suit {oks/tot:.3f} joint {acc:.3f} {time.time()-t0:.0f}s',flush=True)
        if acc>=best:
            best=acc; torch.save(m.state_dict(),ckpt)
    m.load_state_dict(torch.load(ckpt,map_location=dev)); m.eval()
    dummy=torch.randn(1,3,64,64,device=dev)
    torch.onnx.export(m,dummy,os.path.join(MODELS,'cardnet.onnx'),
        input_names=['input'],output_names=['rank_logits','suit_logits'],opset_version=12,do_constant_folding=True)
    json.dump({'ranks':RANKS,'suits':SUITS},open(os.path.join(MODELS,'labels.json'),'w'),indent=2)
    print('BEST joint',round(best,4),'exported models/cardnet.onnx')

if __name__=='__main__': main()
