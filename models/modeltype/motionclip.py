from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..tools.losses import get_loss_function
from utils.clip_loader import tokenize_texts

loss_ce = nn.CrossEntropyLoss()
loss_mse = nn.MSELoss()
cosine_sim = nn.CosineSimilarity(dim=1, eps=1e-6)


class MOTIONCLIP(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
        device,
        lambdas,
        latent_dim,
        outputxyz,
        pose_rep,
        glob,
        glob_rot,
        translation,
        jointstype,
        vertstrans,
        clip_lambdas=None,
        **kwargs,
    ):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.outputxyz = outputxyz
        self.lambdas = lambdas
        self.clip_lambdas = clip_lambdas or {}
        self.latent_dim = latent_dim
        self.pose_rep = pose_rep
        self.glob = glob
        self.glob_rot = glob_rot
        self.device = device
        self.translation = translation
        self.jointstype = jointstype
        self.vertstrans = vertstrans

        self.clip_model = kwargs.get("clip_model")
        self.clip_training = kwargs.get("clip_training", "")
        self.clip_dim = kwargs.get("clip_dim", self._infer_clip_dim(self.clip_model, latent_dim))
        self.motion_to_clip = (
            nn.Identity() if self.latent_dim == self.clip_dim else nn.Linear(self.latent_dim, self.clip_dim)
        )
        self.clip_to_motion = (
            nn.Identity() if self.clip_dim == self.latent_dim else nn.Linear(self.clip_dim, self.latent_dim)
        )

        if self.clip_model is not None:
            if self.clip_training:
                self.clip_model.training = True
            else:
                self.clip_model.eval()

        self.losses = list(self.lambdas) + ["mixed"]
        self.rotation2xyz = None
        self.param2xyz = {
            "pose_rep": self.pose_rep,
            "glob_rot": self.glob_rot,
            "glob": self.glob,
            "jointstype": self.jointstype,
            "translation": self.translation,
            "vertstrans": self.vertstrans,
        }

    @staticmethod
    def _infer_clip_dim(clip_model, fallback_dim: int) -> int:
        if clip_model is None:
            return fallback_dim
        if hasattr(clip_model, "ln_final") and hasattr(clip_model.ln_final, "normalized_shape"):
            normalized_shape = clip_model.ln_final.normalized_shape
            if isinstance(normalized_shape, (tuple, list)):
                return int(normalized_shape[0])
            return int(normalized_shape)
        return fallback_dim

    def _require_clip_model(self):
        if self.clip_model is None:
            raise RuntimeError(
                "A CLIP model is required for text/image alignment or text-conditioned generation. "
                "Install `clip` and keep `clip_text_losses` or generation enabled."
            )

    def _encode_clip_texts(self, texts):
        self._require_clip_model()
        tokens = tokenize_texts(texts).to(self.device)
        return self.clip_model.encode_text(tokens).float()

    def _motion_features_for_clip(self, motion_latent: torch.Tensor) -> torch.Tensor:
        return self.motion_to_clip(motion_latent)

    def _clip_features_to_motion(self, clip_features: torch.Tensor) -> torch.Tensor:
        return self.clip_to_motion(clip_features)

    def rot2xyz(self, x, mask, get_rotations_back=False, **kwargs):
        if self.rotation2xyz is None:
            from ..rotation2xyz import Rotation2xyz
            self.rotation2xyz = Rotation2xyz(device=self.device)
        kargs = self.param2xyz.copy()
        kargs.update(kwargs)
        return self.rotation2xyz(x, mask, get_rotations_back=get_rotations_back, **kargs)

    def compute_loss(self, batch):
        mixed_loss = 0.0
        losses = {}
        for ltype, lam in self.lambdas.items():
            loss_function = get_loss_function(ltype)
            loss = loss_function(self, batch)
            mixed_loss += loss * lam
            losses[ltype] = loss.item()

        mixed_clip_loss, clip_losses = self.compute_clip_losses(batch)
        mixed_loss_with_clip = mixed_loss + mixed_clip_loss
        losses.update(clip_losses)
        losses["mixed_without_clip"] = mixed_loss.item()
        losses["mixed_clip_only"] = mixed_clip_loss if isinstance(mixed_clip_loss, float) else mixed_clip_loss.item()
        losses["mixed_with_clip"] = (
            mixed_loss_with_clip if isinstance(mixed_loss_with_clip, float) else mixed_loss_with_clip.item()
        )
        return mixed_loss_with_clip, losses

    def compute_clip_losses(self, batch):
        mixed_clip_loss = 0.0
        clip_losses = {}
        motion_clip_features = self._motion_features_for_clip(batch["z"])

        if self.clip_training:
            self._require_clip_model()
            for domain in self.clip_training.split("_"):
                if domain == "image":
                    features = self.clip_model.encode_image(batch["clip_images"]).float()
                elif domain == "text":
                    features = self._encode_clip_texts(batch["clip_text"])
                elif domain:
                    raise ValueError(f"Invalid clip domain [{domain}]")
                else:
                    continue

                features_norm = features / features.norm(dim=-1, keepdim=True)
                motion_norm = motion_clip_features / motion_clip_features.norm(dim=-1, keepdim=True)
                logit_scale = self.clip_model.logit_scale.exp()
                logits_per_motion = logit_scale * motion_norm @ features_norm.t()
                logits_per_domain = logits_per_motion.t()
                ground_truth = torch.arange(batch["x"].shape[0], dtype=torch.long, device=self.device)
                ce_from_motion_loss = loss_ce(logits_per_motion, ground_truth)
                ce_from_domain_loss = loss_ce(logits_per_domain, ground_truth)
                clip_mixed_loss = (ce_from_motion_loss + ce_from_domain_loss) / 2.0
                clip_losses[f"{domain}_ce_from_d"] = ce_from_domain_loss.item()
                clip_losses[f"{domain}_ce_from_motion"] = ce_from_motion_loss.item()
                clip_losses[f"{domain}_mixed_ce"] = clip_mixed_loss.item()
                mixed_clip_loss += clip_mixed_loss
            return mixed_clip_loss, clip_losses

        for domain, domain_lambdas in self.clip_lambdas.items():
            if len(domain_lambdas) == 0:
                continue
            self._require_clip_model()
            with torch.no_grad():
                if domain == "image":
                    features = self.clip_model.encode_image(batch["clip_images"]).float()
                elif domain == "text":
                    features = self._encode_clip_texts(batch["clip_text"])
                else:
                    raise ValueError(f"Invalid clip domain [{domain}]")

            features_norm = features / features.norm(dim=-1, keepdim=True)
            motion_norm = motion_clip_features / motion_clip_features.norm(dim=-1, keepdim=True)

            if "ce" in domain_lambdas:
                logit_scale = self.clip_model.logit_scale.exp()
                logits_per_motion = logit_scale * motion_norm @ features_norm.t()
                logits_per_domain = logits_per_motion.t()
                ground_truth = torch.arange(batch["x"].shape[0], dtype=torch.long, device=self.device)
                ce_from_motion_loss = loss_ce(logits_per_motion, ground_truth)
                ce_from_domain_loss = loss_ce(logits_per_domain, ground_truth)
                clip_mixed_loss = (ce_from_motion_loss + ce_from_domain_loss) / 2.0
                clip_losses[f"{domain}_ce_from_d"] = ce_from_domain_loss.item()
                clip_losses[f"{domain}_ce_from_motion"] = ce_from_motion_loss.item()
                clip_losses[f"{domain}_mixed_ce"] = clip_mixed_loss.item()
                mixed_clip_loss += clip_mixed_loss * domain_lambdas["ce"]

            if "mse" in domain_lambdas:
                mse_clip_loss = loss_mse(features, motion_clip_features)
                clip_losses[f"{domain}_mse"] = mse_clip_loss.item()
                mixed_clip_loss += mse_clip_loss * domain_lambdas["mse"]

            if "cosine" in domain_lambdas:
                cosine_loss = (1 - cosine_sim(features_norm, motion_norm)).mean()
                clip_losses[f"{domain}_cosine"] = cosine_loss.item()
                mixed_clip_loss += cosine_loss * domain_lambdas["cosine"]

        return mixed_clip_loss, clip_losses

    @staticmethod
    def lengths_to_mask(lengths):
        max_len = max(lengths)
        if isinstance(max_len, torch.Tensor):
            max_len = max_len.item()
        index = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len)
        return index < lengths.unsqueeze(1)

    def generate_one(self, cls, duration, fact=1, xyz=False):
        y = torch.tensor([cls], dtype=int, device=self.device)[None]
        lengths = torch.tensor([duration], dtype=int, device=self.device)
        mask = self.lengths_to_mask(lengths)
        z = torch.randn(self.latent_dim, device=self.device)[None]
        batch = {"z": fact * z, "y": y, "mask": mask, "lengths": lengths}
        batch = self.decoder(batch)

        if not xyz:
            return batch["output"][0]

        output_xyz = self.rot2xyz(batch["output"], batch["mask"])
        return output_xyz[0]

    def generate(self, classes, durations, nspa=1, is_amass=False, is_clip_features=False, textual_labels=None):
        if is_clip_features:
            assert len(classes.shape) == 3
            assert classes.shape[-1] == self.clip_dim
            clip_features = classes.reshape([-1, self.clip_dim]).to(self.device).float()
            nspa, _ = classes.shape[:2]
            z = self._clip_features_to_motion(clip_features)
            y = clip_features if textual_labels is None else np.array(textual_labels).reshape([-1])
        else:
            z = classes.to(self.device)
            y = classes

        if len(durations.shape) == 1:
            lengths = durations.to(self.device).repeat(nspa)
        else:
            lengths = durations.to(self.device).reshape(z.shape[0])

        mask = self.lengths_to_mask(lengths)
        batch = {"z": z, "y": y, "mask": mask, "lengths": lengths}
        batch = self.decoder(batch)

        if is_amass:
            batch["output"][:, 0] = torch.tensor([1, 0, 0, 0, -1, 0], device=self.device).unsqueeze(0).unsqueeze(2)

        if self.outputxyz:
            batch["output_xyz"] = self.rot2xyz(batch["output"], batch["mask"])
        elif self.pose_rep == "xyz":
            batch["output_xyz"] = batch["output"]
        return batch

    def generate_from_embedding(self, classes, durations, nspa=1, is_amass=False, classes_gaussians=None):
        if nspa is None:
            nspa = 1

        y = classes.to(self.device).repeat(nspa)
        if len(durations.shape) == 1:
            lengths = durations.to(self.device).repeat(nspa)
        else:
            lengths = durations.to(self.device).reshape(y.shape)
        mask = self.lengths_to_mask(lengths)
        classes_np = classes.cpu().detach().numpy()

        motion_samples = np.zeros((classes_np.shape[0], self.latent_dim), dtype="float32")
        for class_label in np.unique(classes_np):
            class_mask = np.where(classes_np == class_label)[0]
            sample_mu = classes_gaussians[class_label]["mu"]
            sample_var = classes_gaussians[class_label]["var"]
            sample = np.random.multivariate_normal(sample_mu, sample_var, size=len(class_mask))
            motion_samples[class_mask, :] = sample

        z = torch.from_numpy(motion_samples).to(self.device)
        batch = {"z": z, "y": y, "mask": mask, "lengths": lengths}
        batch = self.decoder(batch)

        if is_amass:
            batch["output"][:, 0] = torch.tensor([1, 0, 0, 0, -1, 0], device=self.device).unsqueeze(0).unsqueeze(2)

        if self.outputxyz:
            batch["output_xyz"] = self.rot2xyz(batch["output"], batch["mask"])
        elif self.pose_rep == "xyz":
            batch["output_xyz"] = batch["output"]
        return batch

    def generate_from_texts(self, texts, durations):
        clip_features = self._encode_clip_texts(texts).unsqueeze(0)
        batch = self.generate(clip_features, durations, is_clip_features=True, textual_labels=texts)
        batch["y"] = np.array(texts)
        return batch

    def forward(self, batch):
        if self.outputxyz:
            batch["x_xyz"] = self.rot2xyz(batch["x"], batch["mask"])
        elif self.pose_rep == "xyz":
            batch["x_xyz"] = batch["x"]

        batch.update(self.encoder(batch))
        batch["z"] = batch["mu"]
        batch.update(self.decoder(batch))

        if self.outputxyz:
            batch["output_xyz"] = self.rot2xyz(batch["output"], batch["mask"])
        elif self.pose_rep == "xyz":
            batch["output_xyz"] = batch["output"]
        return batch
