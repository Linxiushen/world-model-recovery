"""Run upstream DINO-WM without its Slurm, decord or MuJoCo dependencies.

The learned encoder, action/proprio encoders, transformer and decoder come
from the upstream checkpoint. This adapter only handles loading, device
placement, the published normalization and cached-observation inference.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

UPSTREAM_REVISION = "0a9492fa12044b852ae9e001cc74604b79c8bb0c"
DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
ARCHIVE_SHA256 = "425b0d8c2a4194d3ec996b553575f69409aa5714176b063d8401789db9179482"
CHECKPOINT_SHA256 = "e909f0cec958fc0b49a79f2e85730ae6b5f83dee61a224705f91883eb3bb74c5"
ENCODER_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
ENCODER_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
ACTION_MEAN = (-0.0087, 0.0068)
ACTION_STD = (0.2019, 0.2002)
PROPRIO_MEAN = (236.6155, 264.5674, -2.93032027, 2.54307914)
PROPRIO_STD = (101.1202, 87.0112, 74.84556075, 74.14009094)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _FrozenDino(torch.nn.Module):
    def __init__(self, source: Path):
        super().__init__()
        self.name = "dinov2_vits14"
        self.feature_key = "x_norm_patchtokens"
        self.latent_ndim = 2
        weights = Path(torch.hub.get_dir()) / "checkpoints/dinov2_vits14_pretrain.pth"
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(ENCODER_URL, str(weights), hash_prefix=ENCODER_SHA256)
        if _sha256(weights) != ENCODER_SHA256:
            raise RuntimeError("DINOv2 encoder differs from the pinned official weights")
        self.base_model = torch.hub.load(
            str(source), self.name, source="local", pretrained=True
        )
        self.emb_dim = self.base_model.num_features
        self.patch_size = self.base_model.patch_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.base_model.forward_features(images)[self.feature_key]


class DinoWM:
    """The official PushT model with explicit raw-observation/action units.

    RGB is uint8 B,T,H,W,3 (or H,W,3 / B,H,W,3). Proprio is agent x,y,vx,vy
    in simulator pixel units. Action is an executed relative target in pixel
    units divided by 100, matching the upstream PushT environment. A world
    model action consists of five consecutive environment actions, not one
    action held for five steps.
    """

    def __init__(
        self,
        source_dir: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        device: str = "cpu",
        attention_backend: str = "sdpa",
    ):
        if attention_backend not in {"upstream", "sdpa"}:
            raise ValueError("attention_backend must be upstream or sdpa")
        root = Path(__file__).resolve().parents[2]
        self.source_dir = Path(source_dir or root / ".cache/dino_wm").resolve()
        checkpoint_dir = Path(checkpoint_dir or self.source_dir / "outputs/pusht")
        self.checkpoint_path = checkpoint_dir / "checkpoints/model_latest.pth"
        config_path = checkpoint_dir / "hydra.yaml"
        dino_source = self.source_dir / "dinov2_source"
        if not all(path.exists() for path in (self.checkpoint_path, config_path, dino_source)):
            raise FileNotFoundError(
                "Run python -m integrations.dino_wm.fetch from the repository root first"
            )
        for directory in (self.source_dir, dino_source):
            if str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
        torch.hub.set_dir(str(self.source_dir / ".torchhub"))
        self.device = torch.device(device)
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        self.config = yaml.safe_load(config_path.read_text())
        self.frameskip = int(self.config["frameskip"])
        self.num_hist = int(self.config["num_hist"])
        self.image_size = int(self.config["img_size"])
        checkpoint_sha256 = _sha256(self.checkpoint_path)
        if checkpoint_sha256 != CHECKPOINT_SHA256:
            raise RuntimeError("PushT checkpoint differs from the verified official release")
        # This is a full-module pickle from the upstream OSF release. The
        # fetch command verifies its published archive digest before loading.
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        from models.visual_world_model import VWorldModel

        encoder = payload.get("encoder")
        if encoder is None:
            encoder = _FrozenDino(dino_source)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = VWorldModel(
                image_size=self.image_size,
                num_hist=self.num_hist,
                num_pred=int(self.config["num_pred"]),
                encoder=encoder,
                proprio_encoder=payload["proprio_encoder"],
                action_encoder=payload["action_encoder"],
                decoder=payload.get("decoder"),
                predictor=payload["predictor"],
                proprio_dim=int(self.config["proprio_emb_dim"]),
                action_dim=int(self.config["action_emb_dim"]),
                concat_dim=int(self.config["concat_dim"]),
                num_action_repeat=int(self.config["num_action_repeat"]),
                num_proprio_repeat=int(self.config["num_proprio_repeat"]),
                train_encoder=False,
                train_predictor=True,
                train_decoder=False,
            )
        # Upstream Attention.bias is a plain CUDA tensor, not a buffer.
        # Register the loaded mask so .to(device) carries it correctly.
        for module in self.model.modules():
            bias = getattr(module, "bias", None)
            if (
                module.__class__.__module__ == "models.vit"
                and isinstance(bias, torch.Tensor)
                and not isinstance(bias, torch.nn.Parameter)
                and "bias" not in module._buffers
            ):
                delattr(module, "bias")
                module.register_buffer("bias", bias, persistent=False)
        self.model.to(self.device)
        self.model.eval()
        if attention_backend == "sdpa":
            from .attention import enable_sdpa
            enable_sdpa(self.model.predictor)
        for parameter in self.model.encoder.parameters():
            parameter.requires_grad_(False)
        self.action_mean = self._tensor(ACTION_MEAN)
        self.action_std = self._tensor(ACTION_STD)
        self.proprio_mean = self._tensor(PROPRIO_MEAN)
        self.proprio_std = self._tensor(PROPRIO_STD)
        self.metadata = {
            "source_repository": "https://github.com/gaoyuezhou/dino_wm",
            "source_revision": UPSTREAM_REVISION,
            "dino_revision": DINO_REVISION,
            "archive_sha256": ARCHIVE_SHA256,
            "checkpoint_sha256": checkpoint_sha256,
            "encoder_sha256": _sha256(self.source_dir / ".torchhub/checkpoints/dinov2_vits14_pretrain.pth"),
            "encoder_source_repository": "https://github.com/facebookresearch/dinov2",
            "encoder_weights_url": ENCODER_URL,
            "source_files_sha256": {name: _sha256(self.source_dir / name) for name in (
                "models/visual_world_model.py", "models/vit.py", "models/proprio.py",
                "models/vqvae.py", "models/dino.py", "datasets/img_transforms.py",
                "datasets/pusht_dset.py", "env/pusht/pusht_env.py",
            )},
            "checkpoint_epoch": int(payload.get("epoch", -1)),
            "frameskip": self.frameskip,
            "num_hist": self.num_hist,
            "image_size": self.image_size,
            "device": str(self.device),
            "attention_backend": attention_backend,
            "attention_implementation_sha256": _sha256(
                Path(__file__).with_name("attention.py") if attention_backend == "sdpa"
                else self.source_dir / "models/vit.py"
            ),
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
            "predictor_parameters": sum(p.numel() for p in self.model.predictor.parameters()),
        }

    def _tensor(self, value) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def normalize_actions(self, actions) -> torch.Tensor:
        return (self._tensor(actions) - self.action_mean) / self.action_std

    def normalize_proprio(self, proprio) -> torch.Tensor:
        return (self._tensor(proprio) - self.proprio_mean) / self.proprio_std

    def preprocess(self, rgb, proprio=None) -> dict[str, torch.Tensor]:
        if isinstance(rgb, dict):
            observation = rgb
            proprio = observation["proprio"]
            rgb = observation.get("rgb", observation.get("visual"))
        images = torch.as_tensor(rgb, device=self.device)
        if images.dtype != torch.uint8 or images.shape[-1] != 3:
            raise ValueError("RGB must be uint8 with a final channel dimension of three")
        if images.ndim == 3:
            images = images[None, None]
        elif images.ndim == 4:
            images = images[:, None]
        if images.ndim != 5:
            raise ValueError("RGB must have shape HWC, BHWC or BTHWC")
        position = self._tensor(proprio)
        if position.ndim == 1:
            position = position[None, None]
        elif position.ndim == 2:
            position = position[:, None]
        if position.shape[:2] != images.shape[:2] or position.shape[-1] != 4:
            raise ValueError("Proprioception must match batch/time and have x,y,vx,vy")
        batch, time = images.shape[:2]
        images = images.permute(0, 1, 4, 2, 3).float().reshape(-1, 3, *images.shape[2:4]) / 255
        images = F.interpolate(
            images, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False,
            antialias=True,
        )
        images = (images - 0.5) / 0.5
        return {
            "visual": images.reshape(batch, time, 3, self.image_size, self.image_size),
            "proprio": self.normalize_proprio(position),
        }

    def encode_obs(self, rgb, proprio=None) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            return self.model.encode_obs(self.preprocess(rgb, proprio))

    def action_chunks(self, actions, normalized: bool = False) -> torch.Tensor:
        actions = self._tensor(actions)
        if actions.ndim == 3 and actions.shape[-1] == 2:
            if actions.shape[1] % self.frameskip:
                raise ValueError("Environment action count must be divisible by frameskip")
            actions = actions.reshape(actions.shape[0], -1, self.frameskip, 2)
        if actions.ndim != 4 or actions.shape[-2:] != (self.frameskip, 2):
            raise ValueError("Expected action shape B,H,5,2 or B,(H*5),2")
        if not normalized:
            actions = self.normalize_actions(actions)
        return actions.flatten(-2)

    def combine_latents(self, latent: dict[str, torch.Tensor], normalized_chunks: torch.Tensor):
        """Equivalent to upstream model.encode after visual encoding is cached."""
        action = self.model.encode_act(normalized_chunks)
        visual, proprio = latent["visual"], latent["proprio"]
        if self.model.concat_dim == 0:
            return torch.cat([visual, proprio.unsqueeze(2), action.unsqueeze(2)], dim=2)
        patches = visual.shape[2]
        proprio = proprio.unsqueeze(2).expand(-1, -1, patches, -1)
        action = action.unsqueeze(2).expand(-1, -1, patches, -1)
        return torch.cat([
            visual,
            proprio.repeat(1, 1, 1, self.model.num_proprio_repeat),
            action.repeat(1, 1, 1, self.model.num_action_repeat),
        ], dim=-1)

    def rollout_from_latents(self, latent, actions, normalized: bool = False):
        """Predict through the frozen model; no simulator state enters this call.

        Initial observation latent may have batch one and is expanded over
        candidate actions. Gradients are retained so callers can train or
        optimize actions explicitly; evaluation callers should use no_grad.
        """
        chunks = self.action_chunks(actions, normalized=normalized)
        count, initial_time = chunks.shape[0], latent["visual"].shape[1]
        if chunks.shape[1] < initial_time:
            raise ValueError("At least one action chunk is needed per observed history frame")
        latent = {key: value.expand(count, -1, *([-1] * (value.ndim - 2)))
                  if value.shape[0] == 1 else value for key, value in latent.items()}
        if any(value.shape[0] != count for value in latent.values()):
            raise ValueError("Observation and candidate batch sizes disagree")
        z = self.combine_latents(latent, chunks[:, :initial_time])
        for index in range(initial_time, chunks.shape[1]):
            predicted = self.model.predict(z[:, -self.num_hist:])[:, -1:]
            predicted = self.model.replace_actions_from_z(predicted, chunks[:, index:index + 1])
            z = torch.cat([z, predicted], dim=1)
        predicted = self.model.predict(z[:, -self.num_hist:])[:, -1:]
        z = torch.cat([z, predicted], dim=1)
        return self.model.separate_emb(z)[0]

    def predict_latents(self, rgb, proprio, actions, normalized: bool = False):
        return self.rollout_from_latents(self.encode_obs(rgb, proprio), actions, normalized)

    # Names used by the training/planning modules: both preserve gradients.
    pack_latents = combine_latents
    predict_from_latents = rollout_from_latents

    def decode_latents(self, latent) -> np.ndarray:
        if self.model.decoder is None:
            raise RuntimeError("The upstream checkpoint has no decoder")
        with torch.no_grad():
            decoded, _ = self.model.decode_obs(latent)
        images = (decoded["visual"].clamp(-1, 1) + 1) * 127.5
        return images.round().byte().permute(0, 1, 3, 4, 2).cpu().numpy()

    @staticmethod
    def goal_cost(predicted, goal, proprio_weight: float = 1.0):
        visual = (predicted["visual"][:, -1:] - goal["visual"][:, -1:]).square().mean((1, 2, 3))
        proprio = (predicted["proprio"][:, -1:] - goal["proprio"][:, -1:]).square().mean((1, 2))
        return visual + proprio_weight * proprio
