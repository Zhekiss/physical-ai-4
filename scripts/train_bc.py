"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_image --obs_mode image --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_both_mlp --obs_mode both --proprio_encoder_type mlp
    python3 train_bc.py ... --obs_mode proprio | --obs_mode both --proprio_encoder_type identity

Дополнительно (не меняют поведение по умолчанию):
    --resume                 продолжить с logs/<exp>/checkpoints/last.pt (модель, оптимизатор,
                             scaler, эпоха, лучший eval loss)
    --precision {fp32,bf16,fp16}   fp32 по умолчанию; bf16 — autocast на CPU; fp16 — только CUDA
    --channels_last          NHWC-раскладка для CNN (ускорение на CPU)
"""

import argparse
import contextlib
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def _forward(model, obs_batch, proprio_batch):
    """Вызвать модель только с имеющимися модальностями."""
    if proprio_batch is None:
        return model(obs_batch)
    if obs_batch is None:
        return model(proprio=proprio_batch)
    return model(obs=obs_batch, proprio=proprio_batch)


def _autocast(device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=dtype)


def train_step(
    model,
    optimizer,
    obs_batch,
    action_batch,
    proprio_batch=None,
    scaler=None,
    autocast_dtype=None,
    device_type="cpu",
):
    """Один шаг обучения BC (см. Урок 5): классический цикл PyTorch из 5 шагов.

    obs_batch может быть None (proprio-only), proprio_batch — None (image-only):
    отсутствующая модальность в модель не передаётся. scaler/autocast_dtype —
    необязательные расширения (смешанная точность); по умолчанию fp32.
    """
    optimizer.zero_grad()                                              # 1
    with _autocast(device_type, autocast_dtype):
        pred = _forward(model, obs_batch, proprio_batch)               # 2
    loss = nn.functional.mse_loss(pred.float(), action_batch)          # 3
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()                                  # 4
        scaler.step(optimizer)                                         # 5
        scaler.update()
    else:
        loss.backward()                                                # 4
        optimizer.step()                                               # 5
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--obs_mode",
        choices=["image", "both", "proprio"],
        default="image",
        help="Наблюдения BC-политики: image, both или proprio",
    )
    parser.add_argument(
        "--proprio_encoder_type",
        choices=["mlp", "identity"],
        default="mlp",
        help="Ablation proprio: MLP или прямая конкатенация после нормализации",
    )
    parser.add_argument("--resume", action="store_true",
                        help="Продолжить обучение с logs/<exp>/checkpoints/last.pt")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="fp32 (по умолчанию), bf16 autocast (CPU/CUDA) или fp16 (только CUDA)")
    parser.add_argument("--channels_last", action="store_true",
                        help="channels_last раскладка для CNN-энкодера")
    return parser.parse_args()


class EpisodeDataset(Dataset):
    """Ленивая обёртка над LeRobotDataset: словарь {image?, proprio?, action}.

    obs_mode: image | both | proprio. Источник — только LeRobotDataset v3 (не NPZ).
    В режиме proprio видео не декодируется (читается только Parquet-таблица).
    """

    MODES = ("image", "both", "proprio")

    def __init__(self, data_dir: str, obs_mode: str = "image"):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if obs_mode not in self.MODES:
            raise ValueError(f"obs_mode должен быть одним из {self.MODES}, получено {obs_mode!r}")
        self.obs_mode = obs_mode
        self.use_image = obs_mode in ("image", "both")
        self.use_proprio = obs_mode in ("both", "proprio")
        self.dataset = LeRobotDataset(
            repo_id="local/practice4",
            root=data_dir,
            video_backend="torchcodec",
        )
        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        hf = getattr(self.dataset, "hf_dataset", None)
        if self.obs_mode == "proprio" and hf is not None:
            sample = hf[idx]  # только таблица, без декодирования видео
        else:
            sample = self.dataset[idx]
        item = {"action": sample["action"].to(torch.float32)}
        if self.use_image:
            item["image"] = sample["observation.images.front"].to(torch.float32)
        if self.use_proprio:
            item["proprio"] = sample["observation.proprio"].to(torch.float32)
        return item

    def proprio_array(self):
        """Все проприо-векторы (N,16) из Parquet-таблицы без декодирования видео."""
        hf = getattr(self.dataset, "hf_dataset", None)
        if hf is None:
            return None
        col = hf["observation.proprio"]
        return torch.stack([torch.as_tensor(v, dtype=torch.float32) for v in col]) \
            if not torch.is_tensor(col) else col.to(torch.float32)


def compute_proprio_stats(dataset):
    """Покомпонентные mean/std проприо только по train-датасету.

    Population std (unbiased=False): результат не зависит от размера датасета.
    Возвращает два float32-тензора формы (16,).
    """
    values = dataset.proprio_array() if hasattr(dataset, "proprio_array") else None
    if values is None:
        values = torch.stack([
            torch.as_tensor(dataset[i]["proprio"], dtype=torch.float32)
            for i in range(len(dataset))
        ])
    values = values.to(torch.float32)
    mean = values.mean(dim=0)
    std = values.std(dim=0, unbiased=False)
    return mean, std


def _batch_to_device(batch, device):
    obs = batch["image"].to(device) if "image" in batch else None
    proprio = batch["proprio"].to(device) if "proprio" in batch else None
    actions = batch["action"].to(device)
    return obs, proprio, actions


def evaluate(model, eval_loader, criterion, device, autocast_dtype=None):
    """Eval loss по именованным batch (image/both/proprio), тем же контрактом, что train_step."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in eval_loader:
            obs, proprio, actions = _batch_to_device(batch, device)
            with _autocast(device, autocast_dtype):
                pred = _forward(model, obs, proprio)
            total_loss += criterion(pred.float(), actions).item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def make_checkpoint(model, optimizer, scaler, epoch, train_loss, eval_loss,
                    best_eval_loss, best_epoch, args):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "eval_loss": eval_loss,
        "train_loss": train_loss,
        "best_eval_loss": best_eval_loss,
        "best_epoch": best_epoch,
        "obs_mode": args.obs_mode,
        "proprio_encoder_type": args.proprio_encoder_type,
        "precision": args.precision,
    }


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    autocast_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    if args.precision == "fp16" and device != "cuda":
        raise SystemExit("--precision fp16 поддерживается только на CUDA; используйте bf16 или fp32.")
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16"))
    print(f"Precision: {args.precision} | channels_last: {args.channels_last} | obs_mode: {args.obs_mode} "
          f"| proprio_encoder_type: {args.proprio_encoder_type}")

    train_dataset = EpisodeDataset(args.train_dir, obs_mode=args.obs_mode)
    eval_dataset = EpisodeDataset(args.eval_dir, obs_mode=args.obs_mode)

    use_image = args.obs_mode in ("image", "both")
    use_proprio = args.obs_mode in ("both", "proprio")
    proprio_mean = proprio_std = None
    if use_proprio:
        # статистики — только по train; при resume буферы перезапишутся из state_dict
        proprio_mean, proprio_std = compute_proprio_stats(train_dataset)

    pin = (device == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )

    model = BCPolicy(
        action_dim=8,
        use_image=use_image,
        use_proprio=use_proprio,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        proprio_encoder_type=args.proprio_encoder_type,
    ).to(device)
    if args.channels_last and use_image:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    log_dir = os.path.join("logs", args.exp_name)
    ckpt_dir = os.path.join("logs", args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path = os.path.join(ckpt_dir, "last.pt")
    best_path = os.path.join(ckpt_dir, "best.pt")

    best_eval_loss = float("inf")
    best_epoch = 0
    start_epoch = 1
    train_loss = eval_loss = float("nan")

    if args.resume:
        if not os.path.isfile(last_path):
            raise SystemExit(f"--resume: не найден {last_path}")
        ck = torch.load(last_path, map_location=device, weights_only=True)
        if ck.get("obs_mode", "image") != args.obs_mode or \
                ck.get("proprio_encoder_type", "mlp") != args.proprio_encoder_type:
            raise SystemExit("--resume: obs_mode/proprio_encoder_type не совпадают с checkpoint.")
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scaler_state_dict") is not None and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = ck["epoch"] + 1
        best_eval_loss = ck.get("best_eval_loss", ck["eval_loss"])
        best_epoch = ck.get("best_epoch", ck["epoch"])
        train_loss, eval_loss = ck["train_loss"], ck["eval_loss"]
        torch.manual_seed(args.seed + ck["epoch"])
        print(f"Resumed from {last_path}: epoch {ck['epoch']} done, continue from {start_epoch}")

    writer = SummaryWriter(log_dir=log_dir)

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            obs, proprio, actions = _batch_to_device(batch, device)
            if obs is not None and args.channels_last:
                obs = obs.contiguous(memory_format=torch.channels_last)
            loss_value = train_step(
                model, optimizer, obs, actions, proprio_batch=proprio,
                scaler=scaler, autocast_dtype=autocast_dtype, device_type=device,
            )
            train_loss_sum += loss_value
            n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        eval_loss = evaluate(model, eval_loader, criterion, device, autocast_dtype)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            best_epoch = epoch
            save_atomic(make_checkpoint(model, optimizer, scaler, epoch, train_loss,
                                        eval_loss, best_eval_loss, best_epoch, args), best_path)

        # last.pt обновляется каждую эпоху — по нему работает --resume
        save_atomic(make_checkpoint(model, optimizer, scaler, epoch, train_loss,
                                    eval_loss, best_eval_loss, best_epoch, args), last_path)
        writer.flush()

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s", flush=True)

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
