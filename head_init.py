import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import traceback


def _make_augmented_views(imgs: torch.Tensor, n_views: int = 4) -> list[torch.Tensor]:
    H, W = imgs.shape[-2], imgs.shape[-1]
    views = [imgs]
    if n_views >= 2:
        views.append(TF.hflip(imgs))
    if n_views >= 3:
        ch, cw = int(H * 0.96), int(W * 0.96)
        t, l = (H - ch) // 2, (W - cw) // 2
        c = TF.crop(imgs, t, l, ch, cw)
        views.append(F.interpolate(c, size=(H, W), mode='bilinear', align_corners=False))
    if n_views >= 4:
        ch, cw = int(H * 0.96), int(W * 0.96)
        t, l = (H - ch) // 2, (W - cw) // 2
        c = TF.hflip(TF.crop(imgs, t, l, ch, cw))
        views.append(F.interpolate(c, size=(H, W), mode='bilinear', align_corners=False))
    return views[:n_views]


def init_last_layer(layer: nn.Linear) -> None:
    import torchvision.models as models
    import torchvision.datasets as datasets
    import torchvision.transforms as T
    from torch.utils.data import DataLoader

    data_dir = "./data"
    if not os.path.exists(data_dir):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        return

    # Cache
    cache_path = os.path.join(data_dir, "cache.pt")
    if os.path.exists(cache_path):
        try:
            ckpt = torch.load(cache_path, map_location="cpu", weights_only=True)
            with torch.no_grad():
                layer.weight.copy_(ckpt["weight"])
                layer.bias.copy_(ckpt["bias"])
            return
        except Exception:
            pass

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_views = 4
        print(f"[head_init] Extracting Multi-view ({n_views}) RAW features on {device}...")

        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        backbone.eval().to(device)

        transform = T.Compose([
            T.Resize(224),
            T.ToTensor(),
            T.Normalize(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)),
        ])
        dataset = datasets.CIFAR100(root=data_dir, train=True, download=False, transform=transform)
        loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

        all_feats, all_labels = [], []
        with torch.no_grad():
            for imgs, lbls in loader:
                imgs = imgs.to(device)
                views = _make_augmented_views(imgs, n_views)

                feat_sum = torch.zeros(imgs.shape[0], 512, device=device)
                for v in views:
                    feat_sum += backbone(v)
                all_feats.append((feat_sum / n_views).cpu())
                all_labels.append(lbls)

        X = torch.cat(all_feats).float().to(device)  # (50000, 512)
        y = torch.cat(all_labels).to(device)  # (50000,)

        Y_oh = torch.zeros(len(y), 100, device=device)
        Y_oh[torch.arange(len(y)), y] = 1.0

        # ZCA Whitening
        print("[head_init] Computing ZCA Whitening...")
        X_w, mu_F, W_zca = _zca_whiten(X)

        # Поиск оптимальной Lambda для Ridge Regression
        print("[head_init] Searching for optimal Ridge λ...")
        best_lam, best_acc = 1e-2, 0.0
        best_W_ls = None

        # Перебираем лямбды в логарифмическом масштабе
        lams = torch.logspace(-4, 2, steps=20, device=device)
        I = torch.eye(512, device=device)
        XTX = X_w.T @ X_w
        XTY = X_w.T @ Y_oh

        for lam in lams:
            W_ls = torch.linalg.solve(XTX + lam * I, XTY).T  # (100, 512)
            # Быстрая проверка точности на трейне
            acc = (X_w @ W_ls.T).argmax(1).eq(y).float().mean().item()
            if acc > best_acc:
                best_acc = acc
                best_lam = lam
                best_W_ls = W_ls

        print(f"[head_init] Best λ={best_lam.item():.4f} (Train Acc: {best_acc * 100:.2f}%)")

        # Сворачиваем ZCA в веса (Возвращаемся в сырое пространство)
        print("[head_init] Folding ZCA into weights...")
        W_raw = best_W_ls @ W_zca  # (100, 512)

        # Row Normalization (Применяем на свернутых весах)
        print("[head_init] Applying Row Normalization...")
        W = W_raw / (W_raw.norm(dim=1, keepdim=True) + 1e-8)

        # Temperature Scaling
        print("  [head_init] Temperature Line Search...")
        with torch.no_grad():
            logits_raw = X @ W.T  # X сырые, W свернутые

        best_tau, best_loss = 1.0, float("inf")
        taus = torch.linspace(0.1, 15.0, 100, device=device)

        for tau in taus:
            loss = F.cross_entropy(logits_raw * tau, y).item()
            if loss < best_loss:
                best_loss = loss
                best_tau = tau

        print(f"[head_init] Best τ={best_tau.item():.3f} (CE Loss: {best_loss:.4f})")
        W = W * best_tau

        # Analytical Bias
        print("[head_init] Computing Analytical Bias...")
        mu_Y = 1.0 / 100.0
        b = mu_Y - (W @ mu_F.squeeze(0))

        W = W.cpu()
        b = b.cpu()

        torch.save({
            "weight": W, "bias": b,
            "tau": best_tau.item(), "lam": best_lam.item(), "n_views": n_views,
        }, cache_path)
        print(f"  [head_init] Cached → {cache_path}")

        with torch.no_grad():
            layer.weight.copy_(W)
            layer.bias.copy_(b)

        del backbone, X, X_w, Y_oh, XTX, XTY
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        print("\n[CRITICAL ERROR IN HEAD_INIT]:")
        traceback.print_exc()
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)