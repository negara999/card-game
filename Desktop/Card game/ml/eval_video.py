import sys, glob, cv2, numpy as np, torch, torchvision, torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/Users/negara999/Desktop/Card game/ml')

from ultralytics import YOLO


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

DEV='mps' if torch.backends.mps.is_available() else 'cpu'
ck=torch.load('/tmp/idx_best.pt', map_location=DEV)
model=torchvision.models.resnet18(weights=None); model.fc=torch.nn.Linear(model.fc.in_features,len(ck['names']))
model.load_state_dict(ck['sd']); model=model.to(DEV).eval()
names=ck['names']
det=YOLO('/tmp/allc_runs/c/weights/best.pt')
mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(DEV); std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(DEV)

def classify(crop):
    x=T.functional.to_tensor(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))).unsqueeze(0).to(DEV)
    x=(x-mean)/std
    with torch.no_grad(): p=model(x).softmax(1)[0]
    v,i=p.topk(3)
    return [(names[i[k]], round(float(v[k]),2)) for k in range(3)]

def bright(im):
    return im

def run(dirpath, step=15, limit=40):
    fs=sorted(glob.glob(f'{dirpath}/f*.jpg'))[::step][:limit]
    out=[]
    for f in fs:
        im=cv2.imread(f)
        r=det.predict(im,imgsz=800,conf=0.20,verbose=False)[0]
        if not len(r.boxes): continue
        b=max(r.boxes,key=lambda b:float(b.conf)); x1,y1,x2,y2=map(int,b.xyxy[0].tolist())
        w=x2-x1;h=y2-y1
        reg=im[y1+int(h*0.45):y2, x1:x1+int(w*0.55)]
        if reg.size==0: continue
        crop=center_index(reg,'tl') if False else cv2.resize(reg,(112,112))
        # use full-region classify (center_index expects full card); try both
        out.append((f.split('/')[-1], classify(crop)))
    for n,c in out: print(n,c)
    return out

if __name__=='__main__':
    d=sys.argv[1] if len(sys.argv)>1 else '/tmp/v2mp4'
    run(d)
