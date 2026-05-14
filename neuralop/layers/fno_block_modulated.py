"""FNOBlocks_modulated: FNOBlocks extended with optional time conditioning.

Adds two pathways on top of :class:`FNOBlocks`:

1. Each spectral conv accepts an optional ``t`` and may apply
   :math:`(t, k)`-modulation to its spectral coefficients
   (configured by ``embed`` and ``mode_modulation``; see
   :class:`SpectralConv_modulated` for details).
2. A small per-layer MLP of an embedding of ``t`` produces AdaIN-style
   scale/shift parameters and sigmoid gates for the two residual sums in
   the post-activation block.

When both ``mode_modulation`` and ``norm_modulation`` are ``None`` (or
disabled) the layer is functionally identical to :class:`FNOBlocks` and
``forward`` accepts an optional ``t`` that is ignored.
"""

from typing import List, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

from .channel_mlp import ChannelMLP
from .complex import CGELU, ctanh, ComplexValued
from .fno_block import FNOBlocks
from .normalization_layers import AdaIN, InstanceNorm, BatchNorm
from .skip_connections import skip_connection
from .spectral_convolution import SpectralConv
from .spectral_convolution_modulated import SpectralConv_modulated
from ..utils import validate_scaling_factor

Number = Union[int, float]


class FNOBlocks_modulated(FNOBlocks):
    """FNOBlocks with optional time conditioning.

    Subclass of :class:`FNOBlocks`. See the parent for the inherited
    parameters; this class adds the three dictionary arguments below.
    With all three set to ``None`` (the default) the layer is identical
    to :class:`FNOBlocks` and ``forward`` accepts an optional ``t`` that
    is ignored.

    Parameters
    ----------
    embed : dict or None, optional
        Time-embedding configuration shared by the spectral convs (mode
        modulation) and the norm modulator. See
        :class:`SpectralConv_modulated` for the dict schema.
    mode_modulation : dict or None, optional
        Forwarded to each spectral conv to enable modulation of spectral
        coefficients. See :class:`SpectralConv_modulated` for the dict
        schema.
    norm_modulation : dict or None, optional
        Configuration for AdaIN-style modulation of the two
        normalization layers per block. Keys:

        - ``enabled`` : bool, default ``True``.
        - ``hidden_channels`` : int, default 64.
        - ``modulate1`` : bool, default ``True``. Apply learned
          ``(1 + scale1)*x + shift1`` after the spectral branch's norm.
        - ``modulate1_gate`` : bool, default ``True``. Apply
          ``sigmoid(gate1)`` to the spectral branch before the residual
          add: ``x = sigmoid(gate1)*x_fno + x_skip``.
        - ``modulate2`` : bool, default ``True``. Same as ``modulate1``
          for the channel-MLP branch's norm.
        - ``modulate2_gate`` : bool, default ``True``. Same as
          ``modulate1_gate`` for the channel-MLP branch.

        Modulation is applied only in the post-activation path; passing
        ``preactivation=True`` together with an enabled
        ``norm_modulation`` raises ``ValueError``.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        n_modes,
        resolution_scaling_factor=None,
        n_layers=1,
        max_n_modes=None,
        fno_block_precision="full",
        use_channel_mlp=True,
        channel_mlp_dropout=0,
        channel_mlp_expansion=0.5,
        non_linearity=F.gelu,
        stabilizer=None,
        norm=None,
        ada_in_features=None,
        preactivation=False,
        fno_skip="linear",
        channel_mlp_skip="soft-gating",
        complex_data=False,
        separable=False,
        factorization=None,
        rank=1.0,
        conv_module=SpectralConv_modulated,
        fixed_rank_modes=False,
        implementation="factorized",
        decomposition_kwargs=dict(),
        enforce_hermitian_symmetry=True,
        embed: Optional[dict] = None,
        mode_modulation: Optional[dict] = None,
        norm_modulation: Optional[dict] = None,
    ):
        # We deliberately bypass FNOBlocks.__init__ because the conv
        # constructor needs the extra (embed, mode_modulation) kwargs
        # and the parent's issubclass-based extra-kwarg dispatch is not
        # easily extensible. The init body below mirrors FNOBlocks'
        # exactly, with the conv list construction augmented.
        nn.Module.__init__(self)

        if isinstance(n_modes, int):
            n_modes = [n_modes]
        self._n_modes = n_modes
        self.n_dim = len(n_modes)

        self.resolution_scaling_factor: Union[None, List[List[float]]] = (
            validate_scaling_factor(resolution_scaling_factor, self.n_dim, n_layers)
        )

        self.max_n_modes = max_n_modes
        self.fno_block_precision = fno_block_precision
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_layers = n_layers
        self.stabilizer = stabilizer
        self.rank = rank
        self.factorization = factorization
        self.fixed_rank_modes = fixed_rank_modes
        self.decomposition_kwargs = decomposition_kwargs
        self.fno_skip = fno_skip
        self.channel_mlp_skip = channel_mlp_skip
        self.complex_data = complex_data

        self.use_channel_mlp = use_channel_mlp
        self.channel_mlp_expansion = channel_mlp_expansion
        self.channel_mlp_dropout = channel_mlp_dropout
        self.implementation = implementation
        self.separable = separable
        self.preactivation = preactivation
        self.ada_in_features = ada_in_features
        self.enforce_hermitian_symmetry = enforce_hermitian_symmetry

        if self.complex_data:
            self.non_linearity = CGELU
        else:
            self.non_linearity = non_linearity

        # Augmented conv kwargs: pass embed and mode_modulation to each
        # conv, plus enforce_hermitian_symmetry for SpectralConv subclasses
        # (matches parent FNOBlocks behavior).
        extra_conv_kwargs = dict(embed=embed, mode_modulation=mode_modulation)
        if isinstance(conv_module, type) and issubclass(conv_module, SpectralConv):
            extra_conv_kwargs["enforce_hermitian_symmetry"] = enforce_hermitian_symmetry

        self.convs = nn.ModuleList(
            [
                conv_module(
                    self.in_channels,
                    self.out_channels,
                    self.n_modes,
                    resolution_scaling_factor=(
                        self.resolution_scaling_factor[i]
                        if resolution_scaling_factor is not None
                        else None
                    ),
                    max_n_modes=max_n_modes,
                    rank=rank,
                    fixed_rank_modes=fixed_rank_modes,
                    implementation=implementation,
                    separable=separable,
                    factorization=factorization,
                    fno_block_precision=fno_block_precision,
                    decomposition_kwargs=decomposition_kwargs,
                    complex_data=complex_data,
                    **extra_conv_kwargs,
                )
                for i in range(n_layers)
            ]
        )

        if fno_skip is not None:
            self.fno_skips = nn.ModuleList(
                [
                    skip_connection(
                        self.in_channels,
                        self.out_channels,
                        skip_type=fno_skip,
                        n_dim=self.n_dim,
                    )
                    for _ in range(n_layers)
                ]
            )
        else:
            self.fno_skips = None
        if self.complex_data and self.fno_skips is not None:
            self.fno_skips = nn.ModuleList([ComplexValued(x) for x in self.fno_skips])

        if self.use_channel_mlp:
            self.channel_mlp = nn.ModuleList(
                [
                    ChannelMLP(
                        in_channels=self.out_channels,
                        hidden_channels=round(
                            self.out_channels * channel_mlp_expansion
                        ),
                        dropout=channel_mlp_dropout,
                        n_dim=self.n_dim,
                    )
                    for _ in range(n_layers)
                ]
            )
            if self.complex_data:
                self.channel_mlp = nn.ModuleList(
                    [ComplexValued(x) for x in self.channel_mlp]
                )
            if channel_mlp_skip is not None:
                self.channel_mlp_skips = nn.ModuleList(
                    [
                        skip_connection(
                            self.in_channels,
                            self.out_channels,
                            skip_type=channel_mlp_skip,
                            n_dim=self.n_dim,
                        )
                        for _ in range(n_layers)
                    ]
                )
            else:
                self.channel_mlp_skips = None
            if self.complex_data and self.channel_mlp_skips is not None:
                self.channel_mlp_skips = nn.ModuleList(
                    [ComplexValued(x) for x in self.channel_mlp_skips]
                )

        self.n_norms = 2
        if norm is None:
            self.norm = None
        elif norm == "instance_norm":
            self.norm = nn.ModuleList(
                [InstanceNorm() for _ in range(n_layers * self.n_norms)]
            )
        elif norm == "group_norm":
            self.norm = nn.ModuleList(
                [
                    nn.GroupNorm(num_groups=1, num_channels=self.out_channels)
                    for _ in range(n_layers * self.n_norms)
                ]
            )
        elif norm == "batch_norm":
            self.norm = nn.ModuleList(
                [
                    BatchNorm(n_dim=self.n_dim, num_features=self.out_channels)
                    for _ in range(n_layers * self.n_norms)
                ]
            )
        elif norm == "ada_in":
            self.norm = nn.ModuleList(
                [
                    AdaIN(ada_in_features, out_channels)
                    for _ in range(n_layers * self.n_norms)
                ]
            )
        else:
            raise ValueError(
                f"Got norm={norm} but expected None or one of "
                "[instance_norm, group_norm, batch_norm, ada_in]"
            )

        if self.complex_data and self.norm is not None:
            self.norm = nn.ModuleList([ComplexValued(x) for x in self.norm])

        # ---- Time conditioning state ----
        self._mode_mod_enabled = mode_modulation is not None and mode_modulation.get(
            "enabled", True
        )
        self._norm_mod_enabled = norm_modulation is not None and norm_modulation.get(
            "enabled", True
        )

        if preactivation and self._norm_mod_enabled:
            raise ValueError(
                "norm_modulation is only supported with preactivation=False; "
                "got preactivation=True."
            )

        self._build_time_embedding(embed)
        self._build_norm_modulator(norm_modulation, n_layers)

    # ------------------------------------------------------------------
    # Time-embedding and norm-modulator construction
    # ------------------------------------------------------------------

    def _build_time_embedding(self, embed: Optional[dict]) -> None:
        self.embed_config = embed
        if embed is None:
            return

        embed_dim = int(embed.get("dim", 32))
        alpha = embed.get("alpha", -2.0)
        r = embed.get("r", 10000.0)
        type_t = embed.get("type_t", "sinusoidal")

        self.embed_config["dim"] = embed_dim
        self.embed_config["alpha"] = alpha
        self.embed_config["r"] = r
        self.embed_config["type_t"] = type_t

        self.embed_dim = embed_dim

        if type_t == "power":
            self.register_buffer("t_powers", torch.linspace(alpha, 0.0, embed_dim))
        elif type_t == "sinusoidal":
            indices = torch.arange(0, embed_dim // 2, dtype=torch.float32)
            self.register_buffer("t_inv_freqs", r ** (-2.0 * indices / embed_dim))
        else:
            raise ValueError(f"Unknown embed['type_t']: {type_t!r}")

    def _build_norm_modulator(
        self, norm_modulation: Optional[dict], n_layers: int
    ) -> None:
        self.norm_modulation_config = norm_modulation
        # Default flags; overwritten if a config is provided.
        self._mod_flags = {
            "scale_shift_1": False,
            "gate_1": False,
            "scale_shift_2": False,
            "gate_2": False,
        }
        self.norm_modulator = None
        self._mod_slices = {}

        if not self._norm_mod_enabled:
            return

        if self.embed_config is None:
            raise ValueError(
                "norm_modulation is enabled but `embed` is None. "
                "Both must be provided to enable norm modulation."
            )

        modulate1 = bool(norm_modulation.get("modulate1", True))
        modulate1_gate = bool(norm_modulation.get("modulate1_gate", True))
        modulate2 = bool(norm_modulation.get("modulate2", True))
        modulate2_gate = bool(norm_modulation.get("modulate2_gate", True))
        hidden_channels = int(norm_modulation.get("hidden_channels", 64))

        self._mod_flags = {
            "scale_shift_1": modulate1,
            "gate_1": modulate1_gate,
            "scale_shift_2": modulate2,
            "gate_2": modulate2_gate,
        }

        # Spec for the modulator MLP output: name, channel count, enabled flag.
        specs = [
            ("scale1", self.out_channels, modulate1),
            ("shift1", self.out_channels, modulate1),
            ("gate1", 1, modulate1_gate),
            ("scale2", self.out_channels, modulate2),
            ("shift2", self.out_channels, modulate2),
            ("gate2", 1, modulate2_gate),
        ]

        offset = 0
        for name, dim, enabled in specs:
            if enabled:
                self._mod_slices[name] = slice(offset, offset + dim)
                offset += dim

        total_out_dim = offset
        if total_out_dim == 0:
            return

        self.norm_modulator = nn.ModuleList(
            [
                ChannelMLP(
                    in_channels=self.embed_dim,
                    out_channels=total_out_dim,
                    hidden_channels=hidden_channels,
                    n_dim=1,
                )
                for _ in range(n_layers)
            ]
        )

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _embed_t(self, t: torch.Tensor) -> torch.Tensor:
        """Embed scalar time ``t`` to shape ``(B, embed_dim, 1)``."""
        embed_type = self.embed_config["type_t"]
        if embed_type == "power":
            t_embed = (t.clamp_min(1) ** self.t_powers.unsqueeze(0)) * (t > 0)
        else:  # 'sinusoidal'
            t_scaled = t * self.t_inv_freqs.unsqueeze(0)
            t_embed = torch.cat([torch.sin(t_scaled), torch.cos(t_scaled)], dim=-1)
        return t_embed.unsqueeze(-1)

    def _get_modulation_params(self, t: torch.Tensor, layer_idx: int) -> dict:
        """Return a dict of modulation params for the given layer.

        Each value is shaped ``(B, dim, 1, 1, ...)`` with ``self.n_dim``
        trailing singleton dims so it broadcasts over spatial axes.
        Disabled specs are absent from the returned dict.
        """
        if self.norm_modulator is None:
            return {}
        t_feature = self._embed_t(t)  # (B, embed_dim, 1)
        raw = self.norm_modulator[layer_idx](t_feature)  # (B, total_out_dim, 1)

        spatial = (1,) * self.n_dim
        params = {}
        for name, sl in self._mod_slices.items():
            v = raw[:, sl]  # (B, dim, 1)
            params[name] = v.reshape(v.shape[0], v.shape[1], *spatial)
        return params

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x, index=0, output_shape=None, t=None):
        if not self._mode_mod_enabled and not self._norm_mod_enabled:
            # Inert: identical to plain FNOBlocks.forward
            return super().forward(x, index=index, output_shape=output_shape)

        if self.preactivation:
            return self.forward_with_preactivation(
                x, index=index, output_shape=output_shape, t=t
            )
        return self.forward_with_postactivation(
            x, index=index, output_shape=output_shape, t=t
        )

    def forward_with_postactivation(self, x, index=0, output_shape=None, t=None):
        if self.fno_skips is not None:
            x_skip_fno = self.fno_skips[index](x)
            x_skip_fno = self.convs[index].transform(
                x_skip_fno, output_shape=output_shape
            )

        if self.use_channel_mlp and self.channel_mlp_skips is not None:
            x_skip_channel_mlp = self.channel_mlp_skips[index](x)
            x_skip_channel_mlp = self.convs[index].transform(
                x_skip_channel_mlp, output_shape=output_shape
            )

        if self.stabilizer == "tanh":
            x = ctanh(x) if self.complex_data else torch.tanh(x)

        x_fno = self.convs[index](x, t, output_shape=output_shape)

        if self.norm is not None:
            x_fno = self.norm[self.n_norms * index](x_fno)

        mods = self._get_modulation_params(t, index) if self._norm_mod_enabled else {}

        if self._mod_flags["scale_shift_1"]:
            x_fno = x_fno * (1 + mods["scale1"]) + mods["shift1"]
        if self._mod_flags["gate_1"]:
            x_fno = x_fno * torch.sigmoid(mods["gate1"])

        x = x_fno + x_skip_fno if self.fno_skips is not None else x_fno

        if index < (self.n_layers - 1):
            x = self.non_linearity(x)

        if self.use_channel_mlp:
            x_mlp = self.channel_mlp[index](x)
            if self._mod_flags["gate_2"]:
                x_mlp = x_mlp * torch.sigmoid(mods["gate2"])
            if self.channel_mlp_skips is not None:
                x = x_mlp + x_skip_channel_mlp
            else:
                x = x_mlp

        if self.norm is not None:
            x = self.norm[self.n_norms * index + 1](x)

        if self._mod_flags["scale_shift_2"]:
            x = x * (1 + mods["scale2"]) + mods["shift2"]

        if index < (self.n_layers - 1):
            x = self.non_linearity(x)

        return x

    def forward_with_preactivation(self, x, index=0, output_shape=None, t=None):
        # Norm-modulation is disallowed in this path (validated in __init__);
        # this override exists only to thread t through the conv.
        x = self.non_linearity(x)

        if self.norm is not None:
            x = self.norm[self.n_norms * index](x)

        if self.fno_skips is not None:
            x_skip_fno = self.fno_skips[index](x)
            x_skip_fno = self.convs[index].transform(
                x_skip_fno, output_shape=output_shape
            )

        if self.use_channel_mlp and self.channel_mlp_skips is not None:
            x_skip_channel_mlp = self.channel_mlp_skips[index](x)
            x_skip_channel_mlp = self.convs[index].transform(
                x_skip_channel_mlp, output_shape=output_shape
            )

        if self.stabilizer == "tanh":
            x = ctanh(x) if self.complex_data else torch.tanh(x)

        x_fno = self.convs[index](x, t, output_shape=output_shape)

        x = x_fno + x_skip_fno if self.fno_skips is not None else x_fno

        if index < (self.n_layers - 1):
            x = self.non_linearity(x)

        if self.norm is not None:
            x = self.norm[self.n_norms * index + 1](x)

        if self.use_channel_mlp:
            if self.channel_mlp_skips is not None:
                x = self.channel_mlp[index](x) + x_skip_channel_mlp
            else:
                x = self.channel_mlp[index](x)

        return x
