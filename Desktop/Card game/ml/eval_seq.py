import os, glob, sys, json, numpy as np, cv2, onnxruntime as ort
from collections import Counter
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sess=ort.InferenceSession(os.path.join(ROOT,'models','cardnet.onnx'),providers=['CPUExecutionProvider'])
inp=sess.get_inputs()[0].name
meta=json.load(open(os.path.join(ROOT,'models','labels.json'))); RANKS=meta['ranks']; SUITS=meta['suits']
ORDER = ['AS','AH','AC','KH','KC','KS','KD','QD','QC','QS','QH','JD','JC','JS','JH',
 'TD','TC','TS','TH','9S','9C','9H','9D','8D','8S','8C','8H','7D','7C','7S','7H',
 '6D','6C','6S','6H','5D','5C','5S','5H','4D','4C','4S','4H','3D','3C','3S','3H',
 '2D','2C','2S','2H']
CENTER=[243,266,288,300,313,325,337,340,345,352,377,389,407,431,443,457,469,481,493,501,509,517,525,527,528,537,553,573,593,595,605,621,633,645,651,669,693,711,717,755,763,781,799,815,847,865,899,911,925,961,975]
X0,Y0,X1,Y1=492,312,648,408
def predict(im):
    c=im[Y0:Y1,X0:X1]
    if c.size==0: return None
    c=cv2.resize(c,(64,64),interpolation=cv2.INTER_AREA)
    x=c[:,:,::-1].astype(np.float32)/255.0
    x=np.ascontiguousarray(x.transpose(2,0,1)[None])
    rl,sl=sess.run(None,{inp:x})
    return RANKS[int(rl[0].argmax())]+SUITS[int(sl[0].argmax())]
files=sorted(glob.glob('/tmp/v2mp4/f*.jpg'))
def mid(a,b): return (a+b)//2
ok=0; out=[]
for i,(lbl,c) in enumerate(zip(ORDER,CENTER)):
    lo=238 if i==0 else mid(CENTER[i-1],c); hi=1005 if i==len(ORDER)-1 else mid(c,CENTER[i+1])
    preds=[]
    for n in range(lo,min(hi,len(files))):
        p=predict(cv2.imread(files[n])); 
        if p: preds.append(p)
    maj=Counter(preds).most_common(1)[0][0] if preds else '??'
    out.append(maj); ok+= (maj==lbl)
    print(f'{i:02d} exp {lbl:4s} got {maj:4s} {"OK" if maj==lbl else ""}')
print(f'\nSEQUENCE ACCURACY {ok}/{len(ORDER)} = {ok/len(ORDER):.1%}')
