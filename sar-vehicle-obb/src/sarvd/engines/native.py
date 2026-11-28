"""Native engine: rotated CenterNet ("RotCenterNet"), pure PyTorch, no third-party detector code.

Why this exists: a detector whose code you own outright (no AGPL), that trains and runs fully
offline, accepts torchvision backbones or your own foundation model, and exports to ONNX /
TensorRT without custom ops (no NMS: peaks are picked with a 3x3 max-pool).

Model
  backbone  torchvision ResNet (18/34/50, 1-channel stem) -> C2..C5, or SarFMBackbone -> P3..P5
  neck      FPN top-down to the finest level, then upsampled to stride 4
  heads     heatmap (nc), log-size (2: long/short side), angle (2: cos 2t, sin 2t), offset (2)
Targets   CenterNet Gaussian heatmap at the box centre (stride 4); size/angle/offset regressed
          at the centre cell. Angle uses the double-angle encoding (pi-periodic, no boundary jump).
Loss      penalty-reduced focal loss + L1 terms.
Licence   code: this repo (your choice). torchvision: BSD-3. ImageNet weights: BSD (torchvision).
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import xywhr_to_poly
from .base import Det, Engine, LicenseInfo, count_params, empty_det, file_mb

STRIDE = 4


# ============================================================================ model
def _conv(ci, co, k=3, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class ResNetC2C5(nn.Module):
    def __init__(self, name="resnet18", weights: str | None = None, in_chans=1):
        super().__init__()
        import torchvision

        net = torchvision.models.get_model(name, weights=None)
        if weights:  # local file only -> offline friendly
            sd = torch.load(weights, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
            net.load_state_dict(sd, strict=False)
        if in_chans == 1:
            w = net.conv1.weight.detach().sum(1, keepdim=True)
            net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
            net.conv1.weight.data.copy_(w)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.in_chans = in_chans

    def forward(self, x):
        if self.in_chans == 1 and x.shape[1] != 1:
            x = x.mean(1, keepdim=True)
        x = self.stem(x)
        out = []
        for l in self.layers:
            x = l(x)
            out.append(x)
        return out  # strides 4, 8, 16, 32


class RotCenterNet(nn.Module):
    def __init__(self, nc=1, backbone="resnet18", backbone_weights=None, fm_spec: dict | None = None,
                 neck_ch=128, head_ch=64, in_chans=1):
        super().__init__()
        self.nc = nc
        if fm_spec:
            from ..models.fm_backbone import SarFMBackbone, probe_channels, register

            key = register(fm_spec, "NATIVE_FM")
            chans, strides = probe_channels(key), [8, 16, 32]
            self.backbone = SarFMBackbone(key)
            self.in_mode = "rgb"  # FM wrapper handles channel reduction itself
        else:
            self.backbone = ResNetC2C5(backbone, backbone_weights, in_chans)
            with torch.no_grad():
                chans = [f.shape[1] for f in self.backbone(torch.zeros(1, in_chans, 64, 64))]
            strides = [4, 8, 16, 32]
            self.in_mode = "gray" if in_chans == 1 else "rgb"
        self.lat = nn.ModuleList([nn.Conv2d(c, neck_ch, 1) for c in chans])
        self.smooth = _conv(neck_ch, neck_ch)
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), _conv(neck_ch, neck_ch)) \
            if strides[0] == 8 else nn.Identity()

        def head(co, bias=0.0):
            h = nn.Sequential(_conv(neck_ch, head_ch), nn.Conv2d(head_ch, co, 1))
            nn.init.constant_(h[-1].bias, bias)
            return h

        self.hm = head(nc, -2.19)
        self.wh, self.ang, self.off = head(2), head(2), head(2)

    def forward(self, x):
        feats = self.backbone(x)
        p = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            lat = self.lat[i](feats[i])
            p = lat + F.interpolate(p, size=lat.shape[-2:], mode="nearest")
        p = self.up(self.smooth(p))
        return self.hm(p), self.wh(p), self.ang(p), self.off(p)


# ============================================================================ targets
def poly_to_ls(poly: np.ndarray) -> tuple[float, float, float, float, float]:
    """(4,2) rectangle -> (cx, cy, long, short, theta in [0, pi)) of the long side."""
    c = poly.mean(0)
    e1, e2 = poly[1] - poly[0], poly[2] - poly[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    e, L, S = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
    t = math.atan2(float(e[1]), float(e[0])) % math.pi
    return float(c[0]), float(c[1]), max(L, 1.0), max(S, 1.0), t


def _gaussian_radius(h, w, min_overlap=0.7):
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1 ** 2 - 4 * a1 * c1)) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(b2 ** 2 - 4 * a2 * c2)) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(b3 ** 2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def build_targets(polys: np.ndarray, cls: list[int], size: int, nc: int):
    S = size // STRIDE
    hm = np.zeros((nc, S, S), np.float32)
    reg = np.zeros((6, S, S), np.float32)  # log L, log S, cos2t, sin2t, dx, dy
    mask = np.zeros((S, S), np.float32)
    ys, xs = np.ogrid[:S, :S]
    for p, c in zip(polys, cls):
        cx, cy, L, Sh, t = poly_to_ls(p)
        cx, cy, Lr, Sr = cx / STRIDE, cy / STRIDE, L / STRIDE, Sh / STRIDE
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < S and 0 <= iy < S):
            continue
        r = max(0.0, _gaussian_radius(Sr, Lr)) / 3 + 0.5  # sigma
        g = np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * r * r))
        hm[c] = np.maximum(hm[c], g)
        reg[:, iy, ix] = (math.log(Lr), math.log(Sr), math.cos(2 * t), math.sin(2 * t), cx - ix, cy - iy)
        mask[iy, ix] = 1.0
    return hm, reg, mask


# ============================================================================ data
class ObbTileDataset(torch.utils.data.Dataset):
    """Reads the prepared YOLO-OBB tiles (shared by all engines)."""

    def __init__(self, img_dir: Path, nc: int, augment: bool = False, sar_aug: dict | None = None):
        self.files = sorted(Path(img_dir).glob("*.png"))
        self.lbl_dir = Path(str(img_dir).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\"))
        self.nc, self.augment = nc, augment
        from ..augment import SarPhotometric

        self.photometric = SarPhotometric(sar_aug) if (augment and sar_aug and sar_aug.get("enabled", True)) else None

    def __len__(self):
        return len(self.files)

    def load(self, i):
        img = cv2.imread(str(self.files[i]), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        polys, cls = [], []
        lf = self.lbl_dir / f"{self.files[i].stem}.txt"
        if lf.exists():
            for line in lf.read_text().splitlines():
                v = line.split()
                if len(v) >= 9:
                    cls.append(int(v[0]))
                    polys.append(np.array(v[1:9], np.float32).reshape(4, 2) * np.array([w, h], np.float32))
        return img, np.array(polys, np.float32).reshape(-1, 4, 2), cls

    def __getitem__(self, i):
        img, polys, cls = self.load(i)
        size = img.shape[0]
        if self.augment:
            rng = np.random
            if rng.rand() < 0.5:
                img, polys[..., 0] = img[:, ::-1], size - polys[..., 0]
            if rng.rand() < 0.5:
                img, polys[..., 1] = img[::-1], size - polys[..., 1]
            k = rng.randint(4)
            for _ in range(k):  # rot90 counter-clockwise: (x, y) -> (y, size - x)
                img = np.rot90(img)
                polys = np.stack([polys[..., 1], size - polys[..., 0]], -1)
            img = np.ascontiguousarray(img)
            if self.photometric is not None:
                img = self.photometric.apply_gray(img)
        hm, reg, mask = build_targets(polys, cls, size, self.nc)
        x = torch.from_numpy(img).float().div_(255.0)[None]
        return x, torch.from_numpy(hm), torch.from_numpy(reg), torch.from_numpy(mask)


# ============================================================================ loss / decode
def focal_loss(pred_logits, gt):
    pred = pred_logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** 2 * pos
    neg_loss = torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum().clamp(min=1)
    return -(pos_loss.sum() + neg_loss.sum()) / n


def compute_loss(out, hm, reg, mask, w=(1.0, 1.0, 1.0, 1.0)):
    phm, pwh, pang, poff = out
    l_hm = focal_loss(phm, hm)
    m = mask[:, None]
    n = mask.sum().clamp(min=1)
    l_wh = (F.l1_loss(pwh, reg[:, 0:2], reduction="none") * m).sum() / n
    l_ang = (F.l1_loss(pang, reg[:, 2:4], reduction="none") * m).sum() / n
    l_off = (F.l1_loss(poff, reg[:, 4:6], reduction="none") * m).sum() / n
    total = w[0] * l_hm + w[1] * l_wh + w[2] * l_ang + w[3] * l_off
    return total, dict(hm=l_hm.item(), wh=l_wh.item(), ang=l_ang.item(), off=l_off.item())


@torch.no_grad()
def decode(hm_logits, wh, ang, off, conf=0.25, topk=1000) -> list[Det]:
    B, C, H, W = hm_logits.shape
    hm = hm_logits.sigmoid()
    keep = (F.max_pool2d(hm, 3, 1, 1) == hm).float()
    hm = hm * keep
    scores, idx = hm.view(B, -1).topk(min(topk, C * H * W))
    cls = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = (pix // W).float(), (pix % W).float()
    out = []
    for b in range(B):
        k = scores[b] >= conf
        if not k.any():
            out.append(empty_det())
            continue
        p = pix[b][k]
        gw = lambda t: t[b].view(t.shape[1], -1)[:, p]  # noqa: E731
        lw, a, o = gw(wh), gw(ang), gw(off)
        cx = (xs[b][k] + o[0]) * STRIDE
        cy = (ys[b][k] + o[1]) * STRIDE
        L, S = lw[0].exp() * STRIDE, lw[1].exp() * STRIDE
        t = 0.5 * torch.atan2(a[1], a[0])
        xywhr = torch.stack([cx, cy, L, S, t], 1).cpu().numpy()
        out.append((xywhr_to_poly(xywhr), scores[b][k].cpu().numpy().astype(np.float32),
                    cls[b][k].cpu().numpy().astype(np.int64)))
    return out


# ============================================================================ engine
class NativeEngine(Engine):
    name = "native"
    license = LicenseInfo(
        code="your own (sarvd RotCenterNet; pick MIT/Apache) + torchvision BSD-3",
        weights="none, torchvision ImageNet (BSD) or your own FM",
        deploy_note="No copyleft or commercial restriction from the detector itself; check only your "
                    "training-data and FM-weight terms.",
    )

    # --------------------------------------------------------------- build / load
    @staticmethod
    def build(arch: dict) -> RotCenterNet:
        return RotCenterNet(**arch)

    def load(self, weights, device=None, half=False, **kw):
        self.weights = str(weights)
        dev = device if device not in (None, "") else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(f"cuda:{dev}" if str(dev).isdigit() else dev)
        self.half = half and self.device.type == "cuda"
        if self.weights.endswith(".onnx"):
            import onnxruntime as ort

            prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                    if p in ort.get_available_providers()]
            self.sess = ort.InferenceSession(self.weights, providers=prov)
            self.model = None
            meta = self.sess.get_modelmeta().custom_metadata_map
            self.in_mode = meta.get("in_mode", "gray")
        else:
            ck = torch.load(self.weights, map_location="cpu", weights_only=False)
            self.arch = ck["arch"]
            self.model = self.build(self.arch)
            self.model.load_state_dict(ck["state_dict"])
            self.model.to(self.device).eval()
            if self.half:
                self.model.half()
            self.in_mode = self.model.in_mode
            if ck.get("classes") and not self.cfg.get("data"):
                self.class_names = ck["classes"]
        return self

    def _batch(self, tiles):
        x = np.stack(tiles).astype(np.float32)[:, None] / 255.0
        if self.in_mode == "rgb":
            x = np.repeat(x, 3, 1)
        return x

    def predict(self, tiles, conf=0.25) -> list[Det]:
        x = self._batch(tiles)
        if self.model is None:
            inp = self.sess.get_inputs()[0]
            n, fixed = len(x), inp.shape[0]
            if isinstance(fixed, int) and n < fixed:  # static-batch model: pad
                x = np.concatenate([x, np.zeros((fixed - n,) + x.shape[1:], x.dtype)])
            outs = [torch.from_numpy(o[:n]) for o in self.sess.run(None, {inp.name: x})]
        else:
            t = torch.from_numpy(x).to(self.device)
            outs = self.model(t.half() if self.half else t)
            outs = [o.float() for o in outs]
        return decode(*outs, conf=conf)

    # --------------------------------------------------------------- train
    def train(self, cfg, data_yaml, resume: str | bool | None = "auto", init_from: str | None = None,
              **overrides) -> Path:
        """Train RotCenterNet. ``resume``: auto | force | fresh (see sarvd.resume);
        ``init_from``: warm-start a new run from earlier native weights."""
        import yaml

        from ..resume import archive_run, atomic_save, check_mode

        mode = check_mode("force" if resume is True else resume)
        ncfg = dict(cfg.get("native", {}))
        ncfg.update({k: v for k, v in overrides.items() if v is not None})
        d = yaml.safe_load(Path(data_yaml).read_text())
        root = Path(d["path"])
        classes = [d["names"][k] for k in sorted(d["names"])] if isinstance(d["names"], dict) else list(d["names"])
        nc = len(classes)
        dev = str(ncfg.get("device", cfg["train"].get("device", 0)))
        if dev.isdigit():
            device = torch.device(f"cuda:{dev}") if torch.cuda.is_available() else torch.device("cpu")
        else:
            device = torch.device(dev)
        out_dir = Path(ncfg.get("project", "runs/native")) / ncfg.get("name", "train")
        wdir = out_dir / "weights"

        # ------------------------------------------------------------ resume / skip
        state = None
        if mode != "fresh" and not init_from and (wdir / "last.pt").exists():
            try:
                state = torch.load(wdir / "last.pt", map_location="cpu", weights_only=False)
            except Exception as e:  # noqa: BLE001 - should not happen thanks to atomic saves
                print(f"[resume] {wdir / 'last.pt'} unreadable ({e})")
            if state is not None and (state.get("finished") or "optimizer" not in state):
                if (wdir / "best.pt").exists():
                    print(f"[resume] {out_dir.name} already finished -> {wdir / 'best.pt'}\n"
                          "         use --resume fresh to retrain, or --init-from to continue in a new run")
                    return wdir / "best.pt"
                state = None
        if mode == "force" and state is None:
            raise FileNotFoundError(f"--resume force: no unfinished native checkpoint in {wdir}")
        if state is None and out_dir.exists():
            archive_run(out_dir)

        fm = cfg.get("backbone") if (ncfg.get("backbone") == "fm" and (cfg.get("backbone") or {}).get("factory")) else None
        arch = state["arch"] if state else dict(
            nc=nc, backbone=ncfg.get("backbone", "resnet18") if not fm else "fm",
            backbone_weights=None if init_from else ncfg.get("backbone_weights"), fm_spec=fm,
            neck_ch=ncfg.get("neck_ch", 128), head_ch=ncfg.get("head_ch", 64), in_chans=ncfg.get("in_chans", 1))
        if state:
            arch = dict(arch, backbone_weights=None)  # weights come from the checkpoint
        model = self.build(arch).to(device)
        if init_from:
            src = torch.load(init_from, map_location="cpu", weights_only=False)
            sd, own = src.get("state_dict", src), model.state_dict()
            ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
            model.load_state_dict(ok, strict=False)
            print(f"[init] {len(ok)}/{len(own)} tensors loaded from {init_from}")
        if fm and (cfg.get("backbone") or {}).get("freeze"):
            for p_ in model.backbone.parameters():
                p_.requires_grad = False
        wdir.mkdir(parents=True, exist_ok=True)
        tr = ObbTileDataset(root / d["train"], nc, augment=True, sar_aug=cfg.get("sar_aug"))
        va = ObbTileDataset(root / d["val"], nc, augment=False)
        bs, workers = int(ncfg.get("batch", 16)), int(ncfg.get("workers", 4))
        dl = torch.utils.data.DataLoader(tr, bs, shuffle=True, num_workers=workers, drop_last=len(tr) > bs,
                                         pin_memory=device.type == "cuda", persistent_workers=workers > 0)
        epochs = int(state["epochs"]) if state else int(ncfg.get("epochs", 120))
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(params, lr=float(ncfg.get("lr", 1e-3)), weight_decay=float(ncfg.get("weight_decay", 1e-4)))
        steps = int(state["steps"]) if state else max(1, epochs * len(dl))
        warm = int(state["warm"]) if state else min(500, steps // 10 + 1)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best, log, start = -1.0, [], 1
        if state:
            model.load_state_dict(state["state_dict"])
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            if state.get("scaler"):
                scaler.load_state_dict(state["scaler"])
            best, log, start = state["best"], state["log"], state["epoch"] + 1
            torch.set_rng_state(state["rng"]["torch"])
            np.random.set_state(state["rng"]["numpy"])
            print(f"[resume] continuing {out_dir.name}: {state['epoch']}/{epochs} epochs done, best tile AP50 {best:.3f}")
        val_every = int(ncfg.get("val_every", 5))
        for ep in range(start, epochs + 1):
            model.train()
            t0, agg = time.time(), {}
            for x, hm, reg, mask in dl:
                x, hm, reg, mask = (t.to(device, non_blocking=True) for t in (x, hm, reg, mask))
                if model.in_mode == "rgb":
                    x = x.repeat(1, 3, 1, 1)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    out = model(x)
                loss, parts = compute_loss([o.float() for o in out], hm, reg, mask)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                for k, v in parts.items():
                    agg[k] = agg.get(k, 0) + v / len(dl)
            row = {"epoch": ep, "time_s": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in agg.items()}}
            weights = {"sarvd_engine": "native", "arch": arch, "state_dict": model.state_dict(), "classes": classes,
                       "epoch": ep}
            if ep % val_every == 0 or ep == epochs:
                row["val_AP50"] = self._val(model, va, device, classes)
                if row["val_AP50"] > best:
                    best = row["val_AP50"]
                    atomic_save({**weights, "val_AP50": best}, wdir / "best.pt")
            log.append(row)
            # full training state every epoch -> a cut session loses at most one epoch
            atomic_save({**weights, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                         "scaler": scaler.state_dict(), "best": best, "log": log, "epochs": epochs, "steps": steps,
                         "warm": warm, "finished": ep == epochs,
                         "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}}, wdir / "last.pt")
            print(f"[native] {row}")
            with open(out_dir / "results.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, sorted({k for r in log for k in r}, key=lambda k: (k != "epoch", k)))
                wr.writeheader()
                wr.writerows(log)
        print(f"[native] best tile AP50 {best:.3f} -> {wdir / 'best.pt'}")
        return wdir / "best.pt"

    @torch.no_grad()
    def _val(self, model, ds, device, classes, max_tiles=400) -> float:
        from ..evaluate import evaluate
        from ..labels import Objects

        model.eval()
        dets, gts = {}, {}
        n = min(len(ds), max_tiles)
        for s in range(0, n, 16):
            idx = list(range(s, min(n, s + 16)))
            items = [ds.load(i) for i in idx]
            x = torch.from_numpy(np.stack([it[0] for it in items]).astype(np.float32)[:, None] / 255.0).to(device)
            if model.in_mode == "rgb":
                x = x.repeat(1, 3, 1, 1)
            for i, (P, S, C), it in zip(idx, decode(*model(x), conf=0.01), items):
                dets[str(i)] = Objects(P, [classes[c] for c in C], np.zeros(len(P), bool), S)
                gts[str(i)] = Objects(it[1], [classes[c] for c in it[2]], np.zeros(len(it[1]), bool))
        return round(evaluate(dets, gts, classes)["mAP"], 4)

    # --------------------------------------------------------------- export / info
    def export(self, weights, fmt="onnx", imgsz=512, batch=8, dynamic=True, half=False, **kw) -> Path:
        if fmt != "onnx":
            raise ValueError("native engine exports ONNX; build TensorRT with trtexec on the Jetson (docs/jetson.md)")
        self.load(weights, device="cpu")
        cin = 1 if self.model.in_mode == "gray" else 3
        x = torch.zeros(batch, cin, imgsz, imgsz)
        out = Path(weights).with_suffix(".onnx")
        torch.onnx.export(self.model, x, str(out), input_names=["images"], output_names=["hm", "wh", "ang", "off"],
                          opset_version=17, dynamo=False,
                          # always dynamic batch: ORT/TensorRT (optimisation profiles) handle any tile count
                          dynamic_axes={"images": {0: "batch"}, "hm": {0: "batch"}, "wh": {0: "batch"},
                                        "ang": {0: "batch"}, "off": {0: "batch"}})
        import onnx

        m = onnx.load(str(out))
        for k, v in {"in_mode": self.model.in_mode, "classes": ",".join(self.class_names), "stride": str(STRIDE)}.items():
            e = m.metadata_props.add()
            e.key, e.value = k, v
        onnx.save(m, str(out))
        return out

    def info(self) -> dict:
        d = {"file_MB": file_mb(self.weights)}
        if self.model is not None:
            d["params_M"] = round(count_params(self.model) / 1e6, 2)
        return d
