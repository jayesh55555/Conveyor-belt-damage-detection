
#!/usr/bin/env python3
# Conveyor Belt Damage Detection — Ripik AI Take-Home Assignment
#
# Usage:
#   python pipeline.py \
#     --image_dir  <images_folder> \
#     --output_dir <output_folder> \
#     --label_dir  <labels_folder> \
#     --model      patchcore_belt.pkl \
#     --threshold  <float>   # optional
#
# Install:
#   pip install torch torchvision timm faiss-gpu tqdm opencv-python

import argparse, json, pickle, warnings
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import faiss
from pathlib import Path
from tqdm import tqdm
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = T.Compose([
    T.ToPILImage(), T.Resize((256, 256)), T.ToTensor(),
    T.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        b = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
        self.stem   = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)
        self.layer1 = b.layer1
        self.layer2 = b.layer2
        self.layer3 = b.layer3
        for p in self.parameters(): p.requires_grad = False
    def forward(self, x):
        x = self.stem(x); x = self.layer1(x)
        f2 = self.layer2(x); f3 = self.layer3(f2)
        f3 = nn.functional.interpolate(f3, size=f2.shape[-2:],
                                        mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)

def load_model(pkl_path):
    with open(pkl_path, "rb") as f: state = pickle.load(f)
    ext = FeatureExtractor().to(DEVICE).eval()
    cpu_idx = faiss.deserialize_index(state["index_bytes"])
    idx = cpu_idx
    return ext, idx

def parse_polygon(lp, W, H):
    with open(lp) as f: parts = list(map(float, f.read().split()))
    coords = parts[1:]
    return np.array([[int(coords[i]*W), int(coords[i+1]*H)]
                     for i in range(0, len(coords), 2)], dtype=np.int32)

@torch.no_grad()
def score_image(img_bgr, ext, idx, k=9):
    rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = TRANSFORM(rgb).unsqueeze(0).to(DEVICE)
    fmap   = ext(tensor)
    B, C, H, W = fmap.shape
    patches = fmap.permute(0,2,3,1).reshape(-1,C).cpu().numpy().astype(np.float32)
    dists, _ = idx.search(patches, k)
    scores = dists.mean(1).reshape(H, W)
    heatmap = cv2.resize(scores, (img_bgr.shape[1], img_bgr.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    return float(scores.max()), heatmap

def run_one(img_path, lbl_path, ext, idx, threshold,
            pixel_pct=97, min_area=150, edge_ratio=0.12):
    img = cv2.imread(str(img_path))
    if img is None: raise ValueError(f"Bad image: {img_path}")
    H, W = img.shape[:2]
    out  = img.copy(); dets = {}

    if lbl_path and Path(lbl_path).exists():
        poly  = parse_polygon(lbl_path, W, H)
        mask  = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        roi   = cv2.bitwise_and(img, img, mask=mask)
        x,y,bw,bh = cv2.boundingRect(mask)
        belt  = roi[y:y+bh, x:x+bw]
        mc    = mask[y:y+bh, x:x+bw]
        belt  = cv2.bitwise_and(belt, belt, mask=mc)
        bx, by = x, y
    else:
        bx, by, bw, bh = 0, 0, W, H; belt = img

    sc, heatmap = score_image(belt, ext, idx)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    if sc < threshold: return out, dets

    pval   = np.percentile(heatmap, pixel_pct)
    binary = (heatmap > pval).astype(np.uint8)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kc)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  ko)

    n,_,stats,_ = cv2.connectedComponentsWithStats(binary)
    di = 1
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area: continue
        cx=stats[i,cv2.CC_STAT_LEFT]; cy=stats[i,cv2.CC_STAT_TOP]
        cw=stats[i,cv2.CC_STAT_WIDTH]; ch=stats[i,cv2.CC_STAT_HEIGHT]
        x0=max(0,bx+cx); y0=max(0,by+cy)
        x1=min(W,bx+cx+cw); y1=min(H,by+cy+ch)
        margin=edge_ratio*bw; dcx=cx+cw/2
        cls="edge_damage" if (dcx<margin or dcx>bw-margin) else "scratch"
        col=(0,0,255) if cls=="edge_damage" else (0,165,255)
        cv2.rectangle(out,(x0,y0),(x1,y1),col,2)
        cv2.putText(out,cls,(x0,max(y0-6,10)),cv2.FONT_HERSHEY_SIMPLEX,0.55,col,2)
        dets[str(di)] = {"bbox_coordinates": [int(x0), int(y0), int(x1), int(y1)]}; di+=1
    return out, dets

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--image_dir",  required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--label_dir",  default=None)
    p.add_argument("--model",      required=True)
    p.add_argument("--threshold",  type=float, default=None)
    args=p.parse_args()

    out_dir=Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Device : {DEVICE}")
    print(f"[INFO] Model  : {args.model}")
    ext, idx = load_model(args.model)

    imgs = sorted(Path(args.image_dir).glob("*.jpg")) +            sorted(Path(args.image_dir).glob("*.png"))
    print(f"[INFO] Images : {len(imgs)}")

    if args.threshold is None:
        print("[INFO] Auto-calibrating threshold...")
        sc=[]
        for ip in imgs[:50]:
            img=cv2.imread(str(ip))
            if img is None: continue
            s,_=score_image(img,ext,idx); sc.append(s)
        sc=np.array(sc)
        threshold=float(sc.mean()+2.5*sc.std())
        print(f"[INFO] Threshold: {threshold:.4f}")
    else:
        threshold=args.threshold

    damaged=0
    for ip in tqdm(imgs, desc="Detecting"):
        lp=(Path(args.label_dir)/(ip.stem+".txt")) if args.label_dir else None
        try:
            ann,dets=run_one(ip,lp,ext,idx,threshold)
        except Exception as e:
            print(f"[WARN] {ip.name}: {e}"); continue
        cv2.imwrite(str(out_dir/ip.name),ann)
        with open(out_dir/(ip.stem+".json"),"w") as f: json.dump(dets,f,indent=2)
        if dets: damaged+=1

    print(f"[DONE] {len(imgs)} processed, {damaged} with damage")
    print(f"       Output -> {out_dir}")

if __name__=="__main__":
    main()
