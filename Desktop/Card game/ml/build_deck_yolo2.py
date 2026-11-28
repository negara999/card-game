import glob, cv2, os, sys, shutil, json
sys.path.insert(0,'ml'); import deckbox2
SEG = [(1,3,'2D'),(6,6,'2S'),(7,7,'2S'),(10,10,'2H'),(14,14,'2C'),(15,15,'2C'),(19,19,'2C'),
 (20,20,'3D'),(24,24,'3D'),(25,25,'3H'),(29,29,'3S'),(32,32,'3S'),(33,34,'3S'),(37,38,'3C'),(40,40,'3C'),
 (41,41,'4C'),(46,46,'4H'),(50,50,'4D'),(51,51,'4D'),(53,53,'4S'),(54,54,'5C'),(57,57,'5C'),(58,58,'5S'),
 (62,62,'5D'),(65,66,'5H'),(69,69,'5H'),(70,70,'6D'),(75,75,'6H'),(78,78,'6C'),(82,83,'6C'),(86,86,'6S'),
 (89,89,'6S'),(90,90,'7S'),(93,93,'7S'),(94,95,'7H'),(99,99,'7D'),(100,100,'7D'),(103,103,'8C'),(110,110,'8D'),
 (111,111,'8D'),(114,115,'8S'),(117,117,'8S'),(118,118,'9H'),(122,122,'9D'),(126,126,'9C'),(130,131,'9S'),
 (134,134,'9S'),(135,135,'10S'),(141,141,'10H'),(144,144,'10C'),(145,145,'10C'),(148,148,'10D'),(152,152,'JS'),
 (154,154,'JH'),(155,155,'JD'),(156,156,'JH'),(159,160,'JH'),(165,165,'JH'),(166,166,'JC'),(170,170,'QH'),
 (174,174,'QC'),(178,178,'QD'),(182,182,'QS'),(186,186,'KH'),(190,190,'KS'),(191,191,'KS'),(193,193,'KS'),
 (194,194,'KC'),(198,198,'KD'),(202,202,'AC'),(205,205,'AC'),(206,206,'AS'),(209,210,'AD'),(213,214,'AH')]
def lbl(f2):
    for a,b,c in SEG:
        if a<=f2<=b: return c
    return None
files=sorted(glob.glob('/tmp/deck10/f*.jpg'))
cards=sorted(set(c for _,_,c in SEG), key=lambda x:(['2','3','4','5','6','7','8','9','10','J','Q','K','A'].index(x[:-1]), 'CDHS'.index(x[-1])))
idx={c:i for i,c in enumerate(cards)}
Y='/tmp/deckyolo2'; shutil.rmtree(Y,ignore_errors=True)
for d in ['images/train','images/val','labels/train','labels/val']: os.makedirs(f'{Y}/{d}',exist_ok=True)
made=0; per={}
for i,f in enumerate(files):
    f2=(i+1+2)//5
    c=lbl(f2)
    if c is None: continue
    im=cv2.imread(f); b=deckbox2.card_box(im)
    if b is None: continue
    a,x,y,ww,hh=b; H,W=im.shape[:2]
    split='val' if i%6==0 else 'train'
    name=f'{i+1:05d}.jpg'; shutil.copy(f,f'{Y}/images/{split}/{name}')
    cx=(x+ww/2)/W; cy=(y+hh/2)/H; bw=ww/W; bh=hh/H
    open(f'{Y}/labels/{split}/{name[:-4]}.txt','w').write(f'{idx[c]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')
    made+=1; per[c]=per.get(c,0)+1
names='\n'.join(f'  {i}: {c}' for i,c in enumerate(cards))
open(f'{Y}/data.yaml','w').write(f'path: {Y}\ntrain: images/train\nval: images/val\nnames:\n{names}\n')
json.dump(cards,open(f'{Y}/cards.json','w'))
print('made',made,'train',len(os.listdir(f'{Y}/images/train')),'val',len(os.listdir(f'{Y}/images/val')),'cards',len(cards))
print('min per card', min(per.values()) if per else 0, 'max', max(per.values()) if per else 0)
