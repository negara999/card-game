import os, cv2, numpy as np, json
ORDER = ['AS','AH','AC','KH','KC','KS','KD','QD','QC','QS','QH','JD','JC','JS','JH',
         'TD','TC','TS','TH','9S','9C','9H','9D','8D','8S','8C','8H','7D','7C','7S','7H',
         '6D','6C','6S','6H','5D','5C','5S','5H','4D','4C','4S','4H','3D','3C','3S','3H',
         '2D','2C','2S','2H']
CENTER = [243,266,288,300,313,325,337,340,345,352,377,389,407,431,443,
          457,469,481,493,501,509,517,525,527,528,537,553,573,593,595,605,
          621,633,645,651,669,693,711,717,755,763,781,799,815,847,865,899,
          911,925,961,975]
X0,Y0,X1,Y1 = 492,312,648,408
SRC='/tmp/v2mp4'; OUT='ml/dataset'
os.makedirs(OUT,exist_ok=True)
files=sorted(os.listdir(SRC))
nfiles=len(files)
def mid(a,b): return (a+b)//2
counts={}
for i,(lbl,c) in enumerate(zip(ORDER,CENTER)):
    lo = 238 if i==0 else mid(CENTER[i-1],c)
    hi = 1005 if i==len(ORDER)-1 else mid(c,CENTER[i+1])
    lo=max(238,lo); hi=min(nfiles,hi)
    idxs=list(range(lo,hi,1))[:40]
    for k,n in enumerate(idxs):
        im=cv2.imread(f'{SRC}/f{n:04d}.jpg')
        if im is None: continue
        dx=(k%3-1)*5; dy=(k%2)*4-2
        c2=im[Y0+dy:Y1+dy, X0+dx:X1+dx]
        if c2.size==0: continue
        cv2.imwrite(f'{OUT}/{i:02d}_{lbl}_{n:04d}.png', c2)
    counts[lbl]=len(idxs)
print('cards',len(counts),'total crops',sum(counts.values()))
