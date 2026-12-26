"""Mask R-CNN head-only code from the executed notebook; local path adaptation. Explicit --train/--test."""

import json, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch, torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import OxfordIIITPet
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from sklearn.model_selection import train_test_split
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy import ndimage
import argparse,hashlib
parser=argparse.ArgumentParser(); parser.add_argument("--root",default="."); parser.add_argument("--data-root",default="data_pets"); parser.add_argument("--train",action="store_true"); parser.add_argument("--test",action="store_true"); args=parser.parse_args()

PET_ROOT=Path(args.data_root)
SPLIT_DIR=Path(args.root)/"splits"
OUT_DIR=Path(args.root)/"runs"/"maskrcnn"
SEED = 42
MERGE_BORDER = True
LRS = [0.0025, 0.005, 0.01]
LR_EPOCHS = 3                        # epochs per learning rate
FINAL_EPOCHS = 10                    # total epochs for the best learning rate
BATCH_SIZE = 12
MIN_SIZE, MAX_SIZE = 512, 800
NUM_WORKERS = 2
SMOKE_TEST = False

if SMOKE_TEST:
    LRS, LR_EPOCHS, FINAL_EPOCHS, OUT_DIR = [0.005], 1, 2, Path("maskrcnn_smoke")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(SEED)
base = PET_ROOT / "oxford-iiit-pet"

assert all((SPLIT_DIR/f"{s}.csv").exists() for s in ("train","val","test")), "Restore locked split CSVs."
EXPECTED={"train":"b7993e5429897e817b3dd6cd0a04afc456d99742a36f6b0d80893f7133a4ac41","val":"0791a95ed7b02c01a6b568475f90438464c1f245263443126f4e4667bfa15bc1","test":"e502e02d48cfbabdf6f47eeeefc49767bc63e0b7001b5b67c7c916febfa40a7e"}
for k,h in EXPECTED.items(): assert hashlib.sha256((SPLIT_DIR/f"{k}.csv").read_bytes()).hexdigest()==h
if not base.exists(): OxfordIIITPet(root=PET_ROOT,split="trainval",target_types="category",download=True)
splits = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ["train", "val", "test"]}
if SMOKE_TEST:
    splits = {s: df.head(8) for s, df in splits.items()}
print({s: len(df) for s, df in splits.items()})
assert set(splits["train"]["name"]).isdisjoint(splits["val"]["name"])
assert set(splits["train"]["name"]).isdisjoint(splits["test"]["name"])
def read_trimap(path):
    return np.array(Image.open(path))

def pet_mask(trimap):
    return ((trimap == 1) | (trimap == 3)) if MERGE_BORDER else (trimap == 1)

def mask_to_box(m):
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]

def remove_specks(m, min_frac=0.01):
    labels, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n <= 1:
        return m
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                      # ignore background
    return (sizes >= min_frac * sizes.max())[labels]

class PetInstances(Dataset):
    def __init__(self, df, train=False):
        self.df, self.train = df.reset_index(drop=True), train
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = np.array(Image.open(PET_ROOT / row["image"]).convert("RGB"))
        m = remove_specks(pet_mask(read_trimap(PET_ROOT / row["mask"])))
        if self.train and random.random() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        img = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
        m = torch.from_numpy(m.copy().astype(np.uint8))
        if m.any():
            boxes = torch.tensor([mask_to_box(m.numpy())], dtype=torch.float32)
            labels, masks = torch.ones(1, dtype=torch.int64), m[None]
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)
            masks = torch.zeros((0, *m.shape), dtype=torch.uint8)
        return img, dict(boxes=boxes, labels=labels, masks=masks, image_id=i + 1)

def collate(batch):                      # images have different sizes, so keep lists
    return tuple(zip(*batch))

def make_loader(split, train=False):
    return DataLoader(PetInstances(splits[split], train), batch_size=BATCH_SIZE, shuffle=train,
                      num_workers=NUM_WORKERS, collate_fn=collate,
                      pin_memory=torch.cuda.is_available())
def build_model(pretrained=True):
    model = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None, min_size=MIN_SIZE, max_size=MAX_SIZE,
        box_detections_per_img=20)
    in_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_box, 2)
    in_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, 256, 2)
    model.requires_grad_(False)                      # freeze everything
    model.roi_heads.box_predictor.requires_grad_(True)
    model.roi_heads.mask_predictor.requires_grad_(True)
    return model.to(DEVICE)
def encode(m):
    return mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))

@torch.no_grad()
def predict(model, loader):
    # one dict per image, in split order: boxes, scores, mask RLEs
    model.eval()
    out = []
    for images, _ in loader:
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            preds = model([im.to(DEVICE) for im in images])
        for p in preds:
            masks = (p["masks"][:, 0] > 0.5).cpu().numpy()
            out.append(dict(boxes=p["boxes"].float().cpu().numpy(),
                            scores=p["scores"].float().cpu().numpy(),
                            rles=[encode(m) for m in masks]))
    return out

GT_CACHE = {}
def coco_ground_truth(split):
    if split not in GT_CACHE:
        images, anns = [], []
        for i, row in splits[split].reset_index(drop=True).iterrows():
            m = pet_mask(read_trimap(PET_ROOT / row["mask"]))
            images.append(dict(id=i + 1, height=m.shape[0], width=m.shape[1]))
            if m.any():
                x0, y0, x1, y1 = [int(v) for v in mask_to_box(m)]
                anns.append(dict(id=len(anns) + 1, image_id=i + 1, category_id=1, iscrowd=0,
                                 area=int(m.sum()), bbox=[x0, y0, x1 - x0, y1 - y0],
                                 segmentation=encode(m)))
        coco = COCO()
        coco.dataset = dict(info={}, images=images, annotations=anns,
                            categories=[dict(id=1, name="pet")])
        coco.createIndex()
        GT_CACHE[split] = coco
    return GT_CACHE[split]

def coco_ap(split, preds):
    gt = coco_ground_truth(split)
    res = dict(box_AP=0.0, box_AP50=0.0, mask_AP=0.0, mask_AP50=0.0)
    for kind, iou_type in [("box", "bbox"), ("mask", "segm")]:
        dets = []
        for i, p in enumerate(preds):
            for box, score, rle in zip(p["boxes"], p["scores"], p["rles"]):
                d = dict(image_id=i + 1, category_id=1, score=float(score))
                if iou_type == "bbox":
                    x0, y0, x1, y1 = box.tolist()
                    d["bbox"] = [x0, y0, x1 - x0, y1 - y0]
                else:
                    d["segmentation"] = rle
                dets.append(d)
        if not dets:
            continue
        ev = COCOeval(gt, gt.loadRes(dets), iou_type)
        ev.evaluate(); ev.accumulate(); ev.summarize()
        res[f"{kind}_AP"], res[f"{kind}_AP50"] = float(ev.stats[0]), float(ev.stats[1])
    return res
def train_run(lr, max_epochs):
    set_seed(SEED)
    run = OUT_DIR / f"lr_{lr}"; run.mkdir(exist_ok=True)
    hist_file, last_file, best_file = run / "history.json", run / "last.pt", run / "best.pt"
    history = json.loads(hist_file.read_text()) if hist_file.exists() else []
    if len(history) >= max_epochs:
        print(f"lr={lr}: already has {len(history)} epochs, skipped"); return history

    train_loader, val_loader = make_loader("train", train=True), make_loader("val")
    model = build_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)
    iters = len(train_loader)
    warm = max(1, min(100, iters))
    def factor(step):
        return min(1.0, 0.001 + 0.999 * step / warm)   # warm-up, then constant
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")

    if history and last_file.exists():                      # resume after an interruption
        ck = torch.load(last_file, map_location=DEVICE, weights_only=False)
        history = ck["history"]
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    else:
        history = []

    for epoch in range(len(history) + 1, max_epochs + 1):
        set_seed(SEED + epoch)
        model.train()
        t0, total = time.time(), 0.0
        for images, targets in train_loader:
            images = [im.to(DEVICE) for im in images]
            targets = [{k: v.to(DEVICE) for k, v in t.items() if k != "image_id"} for t in targets]
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Loss became {loss.item()} - lower the learning rate")
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update()
            sched.step()
            total += loss.item()

        ap = coco_ap("val", predict(model, val_loader))
        row = dict(lr=lr, epoch=epoch, train_loss=total / iters, **ap,
                   minutes=(time.time() - t0) / 60)
        if not history or ap["mask_AP"] > max(h["mask_AP"] for h in history):
            torch.save(model.state_dict(), best_file)
        history.append(row)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), history=history), last_file)
        hist_file.write_text(json.dumps(history, indent=1))
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    return history

if args.train:
    lr_hist = pd.DataFrame([row for lr in LRS for row in train_run(lr, LR_EPOCHS)])
    lr_hist = lr_hist[lr_hist["epoch"] <= LR_EPOCHS]     # fair comparison, also on a rerun
    BEST_LR = float(lr_hist.loc[lr_hist["mask_AP"].idxmax(), "lr"])
    print(f"Selected learning rate: {BEST_LR}")
    final_hist = pd.DataFrame(train_run(BEST_LR, FINAL_EPOCHS))
    all_hist = pd.concat([lr_hist[lr_hist["lr"] != BEST_LR], final_hist], ignore_index=True)
    all_hist.to_csv(OUT_DIR / "val_history.csv", index=False)
    
    best = final_hist.loc[final_hist["mask_AP"].idxmax()]
    BEST_EPOCH = int(best["epoch"])
    print(f"Selected: lr={BEST_LR}, epoch={BEST_EPOCH}, VAL mask AP={best['mask_AP']:.4f}")


if args.test:
    all_hist=pd.read_csv(OUT_DIR/"val_history.csv")
    short=all_hist[all_hist.epoch<=LR_EPOCHS]
    BEST_LR=float(short.loc[short.mask_AP.idxmax(),"lr"])
    final_hist=all_hist[all_hist.lr==BEST_LR]
    BEST_EPOCH=int(final_hist.loc[final_hist.mask_AP.idxmax(),"epoch"])
    model = build_model()
    model.load_state_dict(torch.load(OUT_DIR / f"lr_{BEST_LR}" / "best.pt", map_location=DEVICE))
    preds = {s: predict(model, make_loader(s)) for s in ["val", "test"]}
    ap_table = pd.DataFrame({s.upper(): coco_ap(s, preds[s]) for s in ["val", "test"]}).T
    ap_table.to_csv(OUT_DIR / "final_ap.csv")
    print(ap_table.round(4))
    SEM_PRED_DIR = Path("semantic_preds")
    SEM_PET_VALUES = [1]
    IOU_IGNORE_BORDER = False
    
    def union_mask(p, thr, shape):
        keep = [r for r, s in zip(p["rles"], p["scores"]) if s >= thr]
        if not keep:
            return np.zeros(shape, bool)
        return mask_utils.decode(mask_utils.merge(keep)).astype(bool)
    
    def pet_counts(pred, trimap):
        gt = pet_mask(trimap)
        if IOU_IGNORE_BORDER:
            valid = trimap != 3
            pred, gt = pred[valid], gt[valid]
        return int((pred & gt).sum()), int((pred | gt).sum())
    
    def iou_of(counts):
        i, u = counts
        return i / u if u else 1.0
    
    # choose the confidence threshold on VAL
    thr_scores = {}
    val_trimaps = [read_trimap(PET_ROOT / m) for m in splits["val"]["mask"]]
    for thr in [0.05, 0.3, 0.5, 0.7, 0.9]:
        thr_scores[thr] = np.mean([iou_of(pet_counts(union_mask(p, thr, t.shape), t))
                                   for p, t in zip(preds["val"], val_trimaps)])
    SCORE_THR = max(thr_scores, key=thr_scores.get)
    print("VAL mean IoU per threshold:", {k: round(float(v), 4) for k, v in thr_scores.items()})
    print("Selected threshold:", SCORE_THR)
    
    def load_semantic(name, shape):
        f = SEM_PRED_DIR / f"{name}.png"
        if not f.exists():
            return None
        a = np.array(Image.open(f))
        if a.shape != shape:
            a = np.array(Image.fromarray(a).resize((shape[1], shape[0]), Image.NEAREST))
        return np.isin(a, SEM_PET_VALUES)
    rows, totals = [], {"maskrcnn": np.zeros(2), "semantic": np.zeros(2)}
    for i, row in splits["test"].reset_index(drop=True).iterrows():
        t = read_trimap(PET_ROOT / row["mask"])
        c = pet_counts(union_mask(preds["test"][i], SCORE_THR, t.shape), t)
        totals["maskrcnn"] += c
        r = dict(i=i, name=row["name"], species=row["species"], maskrcnn=iou_of(c))
        s = load_semantic(row["name"], t.shape)
        if s is not None:
            c = pet_counts(s, t)
            totals["semantic"] += c
            r["semantic"] = iou_of(c)
        rows.append(r)
    
    iou = pd.DataFrame(rows)
    HAVE_SEM = "semantic" in iou and iou["semantic"].notna().all()
    if not HAVE_SEM:
        n = int(iou["semantic"].notna().sum()) if "semantic" in iou else 0
        print(f"Semantic predictions found for {n}/{len(iou)} TEST images: comparison skipped until all exist.")
    
    models = ["maskrcnn", "semantic"] if HAVE_SEM else ["maskrcnn"]
    summary = pd.DataFrame({m: dict(mean_image_IoU=iou[m].mean(),
                                    dataset_IoU=totals[m][0] / totals[m][1]) for m in models}).T
    print(summary.round(4))
    print(iou.groupby("species")[models].mean().round(4))
    if HAVE_SEM:
        diff = iou["maskrcnn"] - iou["semantic"]
        print(f"Mean difference (Mask R-CNN - semantic): {diff.mean():+.4f} "
              f"+/- {1.96 * diff.std() / np.sqrt(len(diff)):.4f} (95% interval)")
        print(f"Mask R-CNN is better on {(diff > 0).mean():.1%} of TEST images")
    iou.to_csv(OUT_DIR / "test_iou.csv", index=False)
    summary.to_csv(OUT_DIR / "iou_summary.csv")
    iou.groupby("species")[models].mean().to_csv(OUT_DIR / "iou_by_species.csv")
    (OUT_DIR / "selection.json").write_text(json.dumps(dict(
        lr=BEST_LR, epoch=BEST_EPOCH, score_threshold=float(SCORE_THR),
        merge_border=MERGE_BORDER, val_iou_per_threshold={str(k): float(v) for k, v in thr_scores.items()}), indent=2))
    WARMUP = 10                               # untimed runs before measuring
    
    def sync():
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
    
    @torch.inference_mode()
    def time_one(model, img):
        sync(); t0 = time.perf_counter()
        x = img.to(DEVICE)
        sync(); t1 = time.perf_counter()
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            p = model([x])[0]
        sync(); t2 = time.perf_counter()
        keep = p["scores"] >= SCORE_THR
        _ = (p["masks"][keep, 0] > 0.5).any(dim=0).cpu().numpy()   # final pet mask
        sync(); t3 = time.perf_counter()
        return (t2 - t1) * 1000, (t3 - t0) * 1000                  # milliseconds
    
    model.eval()
    test_ds = PetInstances(splits["test"])
    for i in range(min(WARMUP, len(test_ds))):
        time_one(model, test_ds[i][0])
    
    times = pd.DataFrame([time_one(model, test_ds[i][0]) for i in range(len(test_ds))],
                         columns=["model_ms", "end_to_end_ms"])
    times.insert(0, "name", splits["test"]["name"].values)
    
    cols = ["model_ms", "end_to_end_ms"]
    time_summary = pd.DataFrame({c: dict(mean_ms=times[c].mean(), std_ms=times[c].std(),
                                         median_ms=times[c].median(), p95_ms=times[c].quantile(0.95),
                                         images_per_s=1000 / times[c].mean()) for c in cols}).T
    hardware = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    print(f"Device: {hardware} | {len(times)} TEST images | batch size 1 | MIN_SIZE={MIN_SIZE}, MAX_SIZE={MAX_SIZE}")
    print(time_summary.round(2))
    times.to_csv(OUT_DIR / "inference_time_per_image.csv", index=False)
    time_summary.assign(device=hardware).to_csv(OUT_DIR / "inference_time_summary.csv")
