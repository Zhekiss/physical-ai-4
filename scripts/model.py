"""BC-модель (CNN + MLP) и RL-политика (MLP) для PandaPickCube."""

import torch
import torch.nn as nn
import timm


class BCPolicy(nn.Module):
    """Мультимодальная BC-политика: image/proprio → вектор действия.

    Конфигурации (флаги use_image / use_proprio):
      * image   — ResNet-18 → 512 признаков → decoder;
      * proprio — нормализованное проприо → (MLP 16→64→64 | identity) → decoder;
      * both    — конкатенация [image 512 | proprio 64 или 16] → decoder.

    Для режима image имена модулей encoder/decoder и их размеры такие же, как в
    Практике 3, поэтому legacy checkpoint без поля obs_mode загружается без правок.
    Статистики проприо хранятся как buffers (proprio_mean, proprio_std) и попадают
    в state_dict.
    """

    def __init__(
        self,
        action_dim: int = 8,
        encoder_name: str = "resnet18",
        proprio_dim: int = 16,
        use_image: bool = True,
        use_proprio: bool = False,
        proprio_mean=None,
        proprio_std=None,
        proprio_encoder_type: str = "mlp",
    ):
        super().__init__()
        if not use_image and not use_proprio:
            raise ValueError("Нужно включить хотя бы одну модальность.")
        if proprio_encoder_type not in {"mlp", "identity"}:
            raise ValueError("proprio_encoder_type должен быть mlp или identity.")
        self.use_image = use_image
        self.use_proprio = use_proprio
        self.proprio_dim = proprio_dim
        self.proprio_encoder_type = proprio_encoder_type

        feature_dim = 0
        if use_image:
            self.encoder = timm.create_model(encoder_name, pretrained=True, num_classes=0)
            feature_dim += self.encoder.num_features

        if use_proprio:
            if proprio_mean is None or proprio_std is None:
                raise ValueError(
                    "Для use_proprio=True нужны proprio_mean и proprio_std "
                    "(статистики train-датасета или заглушки при загрузке checkpoint)."
                )
            self.register_buffer(
                "proprio_mean", torch.as_tensor(proprio_mean, dtype=torch.float32).clone()
            )
            self.register_buffer(
                "proprio_std", torch.as_tensor(proprio_std, dtype=torch.float32).clone()
            )
            if proprio_encoder_type == "mlp":
                self.proprio_encoder = nn.Sequential(
                    nn.Linear(proprio_dim, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                )
                feature_dim += 64
            else:
                self.proprio_encoder = None
                feature_dim += proprio_dim

        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs=None, proprio=None) -> torch.Tensor:
        """obs: (B,3,H,W) float32 [0,1]; proprio: (B,16) float32 (не нормализовано)."""
        features = []

        if self.use_image:
            if obs is None:
                raise ValueError("Модель использует изображение: передайте obs.")
            if obs.ndim == 3:
                obs = obs.unsqueeze(0)
            if obs.ndim != 4 or obs.shape[1] != 3:
                raise ValueError(
                    "Ожидалось RGB-изображение в формате (B,3,H,W), "
                    f"получена форма {tuple(obs.shape)}"
                )
            if obs.dtype != torch.float32:
                raise TypeError(
                    "Ожидался тензор float32 в диапазоне [0,1], "
                    f"получен тип {obs.dtype}"
                )
            features.append(self.encoder(obs))

        if self.use_proprio:
            if proprio is None:
                raise ValueError("Модель использует проприоцепцию: передайте proprio.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 2 or proprio.shape[1] != self.proprio_dim:
                raise ValueError(
                    f"Ожидалась форма проприо (B,{self.proprio_dim}), "
                    f"получена {tuple(proprio.shape)}"
                )
            normalized = (proprio - self.proprio_mean) / (self.proprio_std + 1e-6)
            if self.proprio_encoder is not None:
                normalized = self.proprio_encoder(normalized)
            features.append(normalized)

        return self.decoder(torch.cat(features, dim=-1))


class RLPolicy(nn.Module):
    """MLP-политика для privileged state → action."""

    def __init__(self, state_dim: int = 29, action_dim: int = 8,
                 hidden_dims: tuple = (512, 256, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ELU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)
