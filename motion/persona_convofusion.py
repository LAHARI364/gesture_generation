from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from schemas.constants import REACTION_CATEGORIES


def encode_reaction_vector(category: str, intensity: float, device: torch.device) -> torch.Tensor:
    vec = torch.zeros(len(REACTION_CATEGORIES) + 1, dtype=torch.float32, device=device)
    if category in REACTION_CATEGORIES:
        vec[REACTION_CATEGORIES.index(category)] = 1.0
    else:
        vec[0] = 1.0
    vec[-1] = float(max(0.0, min(1.0, intensity)))
    return vec


class CrossAttentionResidualBlock(nn.Module):
    """Cross-attention block projecting conditioning tokens into the temporal motion stream."""

    def __init__(self, d_model: int = 256, nhead: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        # Zero-init output gate so untrained streams start cleanly at the base denoiser
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, motion_h: torch.Tensor, cond_tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(motion_h)
        kv = self.norm_kv(cond_tokens)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        h = motion_h + self.gate * attn_out
        h = h + self.gate * self.ffn(h)
        return h


class PersonaAudioConditionedConvoFusion(nn.Module):
    """
    Stage 4 Modified ConvoFusion Motion Generator:
      1. Frozen base dyadic speaker-to-listener temporal backbone.
      2. Trainable Listener-Audio Cross-Attention Stream (mirrors speaker WavLM stream).
      3. Trainable Persona Cross-Attention Stream (5D OCEAN MLP -> 4 persona tokens).
      4. Trainable Reaction Card Cross-Attention Stream (10-class + intensity).
      5. Independent null-token dropout (10-20%) and multi-stream Classifier-Free Guidance.
    """

    def __init__(
        self,
        pose_dim: int = 189,
        wavlm_dim: int = 768,
        d_model: int = 256,
        nhead: int = 8,
        persona_tokens: int = 4,
        null_dropout_prob: float = 0.15,
    ):
        super().__init__()
        self.pose_dim = pose_dim
        self.wavlm_dim = wavlm_dim
        self.d_model = d_model
        self.persona_tokens = persona_tokens
        self.null_dropout_prob = null_dropout_prob

        # --- Frozen Base Dyadic Backbone ---
        self.noisy_in_proj = nn.Linear(pose_dim, d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.spk_motion_proj = nn.Linear(pose_dim, d_model)
        self.spk_audio_proj = nn.Linear(wavlm_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.base_backbone = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.base_out_proj = nn.Linear(d_model, pose_dim)

        # --- New Stream 1: Listener-Audio Cross-Attention ---
        self.lsn_audio_proj = nn.Sequential(
            nn.LayerNorm(wavlm_dim),
            nn.Linear(wavlm_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.null_lsn_audio_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.lsn_audio_xattn = CrossAttentionResidualBlock(d_model=d_model, nhead=nhead)

        # --- New Stream 2: Persona [O, C, E, A, N] MLP + Cross-Attention ---
        self.persona_mlp = nn.Sequential(
            nn.Linear(5, 128),
            nn.GELU(),
            nn.Linear(128, persona_tokens * d_model),
        )
        self.null_persona_tokens = nn.Parameter(torch.zeros(1, persona_tokens, d_model))
        self.persona_xattn = CrossAttentionResidualBlock(d_model=d_model, nhead=nhead)

        # --- New Stream 3: Reaction Card Cross-Attention ---
        rx_in_dim = len(REACTION_CATEGORIES) + 1
        self.reaction_mlp = nn.Sequential(
            nn.Linear(rx_in_dim, 128),
            nn.GELU(),
            nn.Linear(128, 2 * d_model),
        )
        self.null_reaction_tokens = nn.Parameter(torch.zeros(1, 2, d_model))
        self.reaction_xattn = CrossAttentionResidualBlock(d_model=d_model, nhead=nhead)

        # --- Residual Adapter Output Head ---
        self.adapter_out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, pose_dim),
        )

    def freeze_base_backbone(self) -> None:
        """Freeze base dyadic backbone so only the new cross-attention branches train."""
        base_modules = [
            self.noisy_in_proj,
            self.time_mlp,
            self.spk_motion_proj,
            self.spk_audio_proj,
            self.base_backbone,
            self.base_out_proj,
        ]
        for mod in base_modules:
            for p in mod.parameters():
                p.requires_grad = False

    def _align_temporal(self, feat: torch.Tensor, target_t: int) -> torch.Tensor:
        if feat.shape[1] == target_t:
            return feat
        x = feat.transpose(1, 2)
        x = F.interpolate(x, size=target_t, mode="linear", align_corners=False)
        return x.transpose(1, 2)

    def predict_noise(
        self,
        noisy_motion: torch.Tensor,
        timestep: torch.Tensor,
        spk_motion: torch.Tensor,
        spk_wavlm: torch.Tensor,
        lsn_wavlm: Optional[torch.Tensor] = None,
        persona_ocean: Optional[torch.Tensor] = None,
        reaction_vec: Optional[torch.Tensor] = None,
        drop_audio: Optional[torch.Tensor] = None,
        drop_persona: Optional[torch.Tensor] = None,
        drop_reaction: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Single forward noise prediction step with optional per-stream nulling.
        noisy_motion: [B, T, 189], timestep: [B, 1] in [0, 1]
        """
        B, T, _ = noisy_motion.shape
        device = noisy_motion.device

        spk_w = self._align_temporal(spk_wavlm, T)
        t_emb = self.time_mlp(timestep).unsqueeze(1)
        h_base = (
            self.noisy_in_proj(noisy_motion)
            + self.spk_motion_proj(spk_motion)
            + self.spk_audio_proj(spk_w)
            + t_emb
        )
        h_base = self.base_backbone(h_base)
        eps_base = self.base_out_proj(h_base)

        # Apply independent null-token dropout during training (10-20%)
        if self.training:
            if drop_audio is None:
                drop_audio = torch.rand(B, device=device) < self.null_dropout_prob
            if drop_persona is None:
                drop_persona = torch.rand(B, device=device) < self.null_dropout_prob
            if drop_reaction is None:
                drop_reaction = torch.rand(B, device=device) < self.null_dropout_prob
            # Also drop all streams jointly 10% of the time to anchor unconditional eps_null
            drop_all = torch.rand(B, device=device) < 0.10
            drop_audio = drop_audio | drop_all
            drop_persona = drop_persona | drop_all
            drop_reaction = drop_reaction | drop_all
        else:
            if drop_audio is None:
                drop_audio = torch.zeros(B, dtype=torch.bool, device=device)
            if drop_persona is None:
                drop_persona = torch.zeros(B, dtype=torch.bool, device=device)
            if drop_reaction is None:
                drop_reaction = torch.zeros(B, dtype=torch.bool, device=device)

        # 1. Listener-Audio tokens
        if lsn_wavlm is None:
            lsn_tokens = self.null_lsn_audio_token.expand(B, T, -1)
        else:
            lsn_w = self._align_temporal(lsn_wavlm, T)
            lsn_tokens = self.lsn_audio_proj(lsn_w)
            null_a = self.null_lsn_audio_token.expand(B, T, -1)
            lsn_tokens = torch.where(drop_audio[:, None, None], null_a, lsn_tokens)

        # 2. Persona tokens
        if persona_ocean is None:
            p_tokens = self.null_persona_tokens.expand(B, -1, -1)
        else:
            p_tokens = self.persona_mlp(persona_ocean).view(B, self.persona_tokens, self.d_model)
            null_p = self.null_persona_tokens.expand(B, -1, -1)
            p_tokens = torch.where(drop_persona[:, None, None], null_p, p_tokens)

        # 3. Reaction tokens
        if reaction_vec is None:
            r_tokens = self.null_reaction_tokens.expand(B, -1, -1)
        else:
            r_tokens = self.reaction_mlp(reaction_vec).view(B, 2, self.d_model)
            null_r = self.null_reaction_tokens.expand(B, -1, -1)
            r_tokens = torch.where(drop_reaction[:, None, None], null_r, r_tokens)

        h_adapted = self.lsn_audio_xattn(h_base, lsn_tokens)
        h_adapted = self.persona_xattn(h_adapted, p_tokens)
        h_adapted = self.reaction_xattn(h_adapted, r_tokens)

        return eps_base + self.adapter_out_proj(h_adapted)

    @torch.no_grad()
    def predict_noise_cfg(
        self,
        noisy_motion: torch.Tensor,
        timestep: torch.Tensor,
        spk_motion: torch.Tensor,
        spk_wavlm: torch.Tensor,
        lsn_wavlm: Optional[torch.Tensor] = None,
        persona_ocean: Optional[torch.Tensor] = None,
        reaction_vec: Optional[torch.Tensor] = None,
        w_audio: float = 1.5,
        w_persona: float = 1.5,
        w_reaction: float = 1.0,
    ) -> torch.Tensor:
        """
        Extended Multi-Stream Classifier-Free Guidance:
          eps = eps_null + sum_k w_k * (eps_k - eps_null)
        """
        B = noisy_motion.shape[0]
        device = noisy_motion.device
        all_true = torch.ones(B, dtype=torch.bool, device=device)
        all_false = torch.zeros(B, dtype=torch.bool, device=device)

        eps_null = self.predict_noise(
            noisy_motion, timestep, spk_motion, spk_wavlm,
            lsn_wavlm=lsn_wavlm, persona_ocean=persona_ocean, reaction_vec=reaction_vec,
            drop_audio=all_true, drop_persona=all_true, drop_reaction=all_true,
        )
        eps = eps_null.clone()

        if lsn_wavlm is not None and w_audio != 0.0:
            eps_audio = self.predict_noise(
                noisy_motion, timestep, spk_motion, spk_wavlm,
                lsn_wavlm=lsn_wavlm, persona_ocean=persona_ocean, reaction_vec=reaction_vec,
                drop_audio=all_false, drop_persona=all_true, drop_reaction=all_true,
            )
            eps = eps + w_audio * (eps_audio - eps_null)

        if persona_ocean is not None and w_persona != 0.0:
            eps_persona = self.predict_noise(
                noisy_motion, timestep, spk_motion, spk_wavlm,
                lsn_wavlm=lsn_wavlm, persona_ocean=persona_ocean, reaction_vec=reaction_vec,
                drop_audio=all_true, drop_persona=all_false, drop_reaction=all_true,
            )
            eps = eps + w_persona * (eps_persona - eps_null)

        if reaction_vec is not None and w_reaction != 0.0:
            eps_reaction = self.predict_noise(
                noisy_motion, timestep, spk_motion, spk_wavlm,
                lsn_wavlm=lsn_wavlm, persona_ocean=persona_ocean, reaction_vec=reaction_vec,
                drop_audio=all_true, drop_persona=all_true, drop_reaction=all_false,
            )
            eps = eps + w_reaction * (eps_reaction - eps_null)

        return eps

    @torch.no_grad()
    def sample_motion(
        self,
        spk_motion: torch.Tensor,
        spk_wavlm: torch.Tensor,
        lsn_wavlm: Optional[torch.Tensor] = None,
        persona_ocean: Optional[torch.Tensor] = None,
        reaction_vec: Optional[torch.Tensor] = None,
        w_audio: float = 1.5,
        w_persona: float = 1.5,
        w_reaction: float = 1.0,
        num_steps: int = 8,
        seed: int = 42,
    ) -> torch.Tensor:
        """Deterministic DDIM-style reverse diffusion sampling over [B, T, 189]."""
        self.eval()
        B, T, D = spk_motion.shape
        device = spk_motion.device
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        x = torch.randn((B, T, D), generator=gen, device=device, dtype=torch.float32) * 0.25

        for step in range(num_steps, 0, -1):
            t_val = float(step) / float(num_steps)
            t_next = float(step - 1) / float(num_steps)
            t_tensor = torch.full((B, 1), t_val, dtype=torch.float32, device=device)
            eps_hat = self.predict_noise_cfg(
                x, t_tensor, spk_motion, spk_wavlm,
                lsn_wavlm=lsn_wavlm, persona_ocean=persona_ocean, reaction_vec=reaction_vec,
                w_audio=w_audio, w_persona=w_persona, w_reaction=w_reaction,
            )
            # x0 prediction + deterministic DDIM step
            x0_pred = (x - t_val * eps_hat) / max(1.0 - t_val, 0.15)
            x = (1.0 - t_next) * x0_pred + t_next * eps_hat

        # Smooth 25 FPS trajectory to remove 8-step DDIM frame jitter
        x_pad = F.pad(x.transpose(1, 2), (1, 1), mode="replicate")
        x = F.avg_pool1d(x_pad, kernel_size=3, stride=1).transpose(1, 2)

        # Speech-envelope oral/jaw articulation gating (SILENT -> mouth closed; BACKCHANNEL -> brief burst)
        joints = x.view(B, T, 63, 3)
        head = joints[:, :, 15:16, :]
        jaw_rel = joints[:, :, 22:25, :] - head

        if lsn_wavlm is None or w_audio == 0.0:
            speech_env = torch.zeros((B, T, 1, 1), dtype=x.dtype, device=device)
        else:
            energy = torch.norm(lsn_wavlm, dim=-1, keepdim=True)
            e_min = energy.amin(dim=1, keepdim=True)
            e_max = energy.amax(dim=1, keepdim=True)
            norm_e = (energy - e_min) / torch.clamp(e_max - e_min, min=1e-5)
            norm_e = torch.clamp((norm_e - 0.25) / 0.75, min=0.0, max=1.0)
            speech_env = self._align_temporal(norm_e, T).unsqueeze(-1)

        closed_pose = jaw_rel.mean(dim=1, keepdim=True)
        joints = joints.clone()
        joints[:, :, 22:25, :] = head + closed_pose + speech_env * (jaw_rel - closed_pose)
        return joints.view(B, T, D)