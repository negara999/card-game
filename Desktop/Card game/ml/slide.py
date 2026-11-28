import os, sys, glob, json, numpy as np, cv2, onnxruntime as ort
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sess=ort.InferenceSession(os.path.join(ROOT,'models','cardnet.onnx'),providers=['CPUExecutionProvider'])
inp=sess.get_inputs()[0].name
meta=json.load(open(os.path.join(ROOT,'models','labels.json')));RANKS=meta['ranks'];SUITS=meta['suits']
def classify(batch):
    rl,sl=sess.run(None,{inp:batch})
    return rl,sl
def softmax(x):
    x=x-x.max(1,keepdims=True); e=np.exp(x); return e/e.sum(1,keepdims=True)
def scan(frame, workw=640):
    h,w=frame.shape[:2]; s=workw/w
    f=cv2.resize(frame,(workw,int(h*s)))
    # window sizes (the 156x96 training crop at this scale) across a few scales
    base_w=int(156*s); base_h=int(96*s)
    wins=[]
    for mult in [1.0,1.4,1.9,2.6]:
        wins.append((int(base_w*mult),int(base_h*mult)))
    crops=[]; metas=[]
    for (ww,hh) in wins:
        if ww>=f.shape[1] or hh>=f.shape[0]: continue
        stepx=max(12,ww//4); stepy=max(12,hh//4)
        for y in range(0,f.shape[0]-hh,stepy):
            for x in range(0,f.shape[1]-ww,stepx):
                c=f[y:y+hh,x:x+ww]
                crops.append(cv2.resize(c,(64,64)))
                metas.append((x,y,ww,hh))
    if not crops: return None
    batch=np.stack([c[:,:,::-1].astype(np.float32)/255.0 for c in crops]).transpose(0,3,1,2)
    rl,sl=classify(np.ascontiguousarray(batch))
    rp=softmax(rl); sp=softmax(sl)
    joint=rp.max(1)*sp.max(1)
    i=int(joint.argmax())
    x,y,ww,hh=metas[i]
    return (RANKS[int(rl[i].argmax())]+SUITS[int(sl[i].argmax())],
            float(joint[i]), (int(x/s),int(y/s),int(ww/s),int(hh/s)), len(crops))
if __name__=='__main__':
    files=sorted(glob.glob(sys.argv[1]))
    for n in [int(x) for x in sys.argv[2].split(',')]:
        im=cv2.imread(files[n-1])
        print(f'f{n}:', scan(im))
