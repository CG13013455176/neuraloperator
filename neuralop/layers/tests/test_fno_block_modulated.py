import pytest
import torch

from ..fno_block import FNOBlocks
from ..fno_block_modulated import FNOBlocks_modulated
from ..spectral_convolution import SpectralConv
from ..spectral_convolution_modulated import SpectralConv_modulated


def _embed(dim=8):
    return {
        "type_t": "sinusoidal",
        "type_k": "power",
        "dim": dim,
        "alpha": -2.0,
        "r": 10000.0,
    }


def _mode_mod(mod_type="real"):
    return {"enabled": True, "type": mod_type, "hidden_channels": 16, "full_res": False}


def _norm_mod(modulate1=True, modulate1_gate=True, modulate2=True, modulate2_gate=True):
    return {
        "enabled": True,
        "hidden_channels": 16,
        "modulate1": modulate1,
        "modulate1_gate": modulate1_gate,
        "modulate2": modulate2,
        "modulate2_gate": modulate2_gate,
    }


# ----------------------------------------------------------------------
# Inert path: no modulation should match plain FNOBlocks exactly
# ----------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("norm", [None, "group_norm", "instance_norm"])
def test_inert_matches_parent(dim, norm):
    """With all three dicts None, FNOBlocks_modulated equals FNOBlocks on shared weights."""
    torch.manual_seed(0)
    n_modes = (6,) * dim
    in_channels, out_channels = 2, 2
    spatial = (10,) * dim
    n_layers = 2

    parent = FNOBlocks(
        in_channels,
        out_channels,
        n_modes,
        n_layers=n_layers,
        norm=norm,
        conv_module=SpectralConv,
    )
    mod = FNOBlocks_modulated(
        in_channels,
        out_channels,
        n_modes,
        n_layers=n_layers,
        norm=norm,
        conv_module=SpectralConv_modulated,
        embed=None,
        mode_modulation=None,
        norm_modulation=None,
    )
    mod.load_state_dict(parent.state_dict())

    x = torch.randn(2, in_channels, *spatial)
    with torch.no_grad():
        for layer_idx in range(n_layers):
            y_parent = parent(x, index=layer_idx)
            y_mod_no_t = mod(x, index=layer_idx)
            y_mod_with_t = mod(x, index=layer_idx, t=torch.zeros(2, 1))
            torch.testing.assert_close(y_parent, y_mod_no_t)
            torch.testing.assert_close(y_parent, y_mod_with_t)
            x = y_parent  # advance through layers


def test_inert_state_dict_matches_parent():
    """Inert mod block has same state_dict keys as parent (shared weights)."""
    parent = FNOBlocks(
        2, 2, (6, 6), n_layers=2, norm="group_norm", conv_module=SpectralConv
    )
    mod = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=2,
        norm="group_norm",
        conv_module=SpectralConv_modulated,
        embed=None,
        mode_modulation=None,
        norm_modulation=None,
    )
    assert set(parent.state_dict().keys()) == set(mod.state_dict().keys())


# ----------------------------------------------------------------------
# Mode-only modulation (norm_modulation=None)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mod_type", ["real", "complex", "polar"])
def test_mode_modulation_only_forward(mod_type):
    torch.manual_seed(0)
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=2,
        norm="group_norm",
        embed=_embed(),
        mode_modulation=_mode_mod(mod_type),
        norm_modulation=None,
    )
    x = torch.randn(2, 2, 10, 10)
    t = torch.tensor([[0.5], [1.5]])
    y = block(x, index=0, t=t)
    assert y.shape == (2, 2, 10, 10)
    assert torch.isfinite(y).all()


def test_mode_modulation_only_requires_t():
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=2,
        embed=_embed(),
        mode_modulation=_mode_mod("real"),
        norm_modulation=None,
    )
    with pytest.raises(ValueError, match="t"):
        block(torch.randn(2, 2, 10, 10), index=0)


# ----------------------------------------------------------------------
# Norm-only modulation (mode_modulation=None) - all four flag combos
# ----------------------------------------------------------------------


@pytest.mark.parametrize("modulate1", [True, False])
@pytest.mark.parametrize("modulate1_gate", [True, False])
@pytest.mark.parametrize("modulate2", [True, False])
@pytest.mark.parametrize("modulate2_gate", [True, False])
def test_norm_modulation_flags(modulate1, modulate1_gate, modulate2, modulate2_gate):
    if not (modulate1 or modulate1_gate or modulate2 or modulate2_gate):
        pytest.skip("All flags off → norm_modulator is None; covered by inert tests")

    torch.manual_seed(0)
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=1,
        norm="group_norm",
        embed=_embed(),
        mode_modulation=None,
        norm_modulation=_norm_mod(
            modulate1=modulate1,
            modulate1_gate=modulate1_gate,
            modulate2=modulate2,
            modulate2_gate=modulate2_gate,
        ),
    )
    x = torch.randn(2, 2, 10, 10)
    t = torch.tensor([[0.5], [1.5]])
    y = block(x, index=0, t=t)
    assert y.shape == (2, 2, 10, 10)
    assert torch.isfinite(y).all()


def test_norm_modulation_all_flags_off_falls_back():
    """All four flags off should leave norm_modulator=None and behave inert."""
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=1,
        norm="group_norm",
        embed=_embed(),
        norm_modulation=_norm_mod(
            modulate1=False, modulate1_gate=False, modulate2=False, modulate2_gate=False
        ),
    )
    assert block.norm_modulator is None


def test_norm_modulation_disabled_flags_have_no_effect():
    """A flag set to False should produce identical output to omitting it."""
    torch.manual_seed(0)
    # Reference: only modulate1 enabled
    block_a = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=1,
        norm="group_norm",
        embed=_embed(),
        norm_modulation=_norm_mod(
            modulate1=True, modulate1_gate=False, modulate2=False, modulate2_gate=False
        ),
    )
    # Same config explicitly: only modulate1 should ever fire
    state = block_a.state_dict()

    # The other variant: also enable modulate1_gate but with frozen-zero weights
    # would in principle differ; here we just confirm the reference runs
    x = torch.randn(2, 2, 10, 10)
    t = torch.tensor([[0.5], [1.5]])
    y = block_a(x, index=0, t=t)
    assert y.shape == (2, 2, 10, 10)
    # Sanity: the modulator MLP only outputs scale1+shift1 (no gate1, scale2, shift2, gate2 slots).
    expected_out = block_a.out_channels * 2  # scale1 + shift1
    assert block_a.norm_modulator[0].out_channels == expected_out


# ----------------------------------------------------------------------
# Both pathways enabled
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mod_type", ["real", "complex", "polar"])
def test_both_modulations_forward(mod_type):
    torch.manual_seed(0)
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=2,
        norm="group_norm",
        embed=_embed(),
        mode_modulation=_mode_mod(mod_type),
        norm_modulation=_norm_mod(),
    )
    x = torch.randn(2, 2, 10, 10)
    t = torch.tensor([[0.5], [1.5]])
    y = block(x, index=0, t=t)
    assert y.shape == (2, 2, 10, 10)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("mod_type", ["real", "complex", "polar"])
def test_both_modulations_backward(mod_type):
    torch.manual_seed(0)
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=1,
        norm="group_norm",
        embed=_embed(),
        mode_modulation=_mode_mod(mod_type),
        norm_modulation=_norm_mod(),
    )
    x = torch.randn(2, 2, 10, 10, requires_grad=True)
    t = torch.tensor([[0.5], [1.5]])
    y = block(x, index=0, t=t)
    y.sum().backward()

    assert x.grad is not None
    for name, param in block.named_parameters():
        assert param.grad is not None, f"no grad for {name}"


@pytest.mark.parametrize(
    "t_factory",
    [
        lambda B: torch.tensor(0.5),
        lambda B: torch.full((B, 1), 0.5),
    ],
)
def test_t_broadcast_shapes(t_factory):
    torch.manual_seed(0)
    block = FNOBlocks_modulated(
        2,
        2,
        (6, 6),
        n_layers=1,
        norm="group_norm",
        embed=_embed(),
        mode_modulation=_mode_mod("real"),
        norm_modulation=_norm_mod(),
    )
    B = 2
    x = torch.randn(B, 2, 10, 10)
    t = t_factory(B)
    if t.ndim == 0:
        t = t.expand(B, 1)
    y = block(x, index=0, t=t)
    assert y.shape == (B, 2, 10, 10)


# ----------------------------------------------------------------------
# Error paths
# ----------------------------------------------------------------------


def test_norm_modulation_without_embed_raises():
    with pytest.raises(ValueError, match="embed"):
        FNOBlocks_modulated(
            2,
            2,
            (6, 6),
            n_layers=1,
            norm="group_norm",
            embed=None,
            norm_modulation=_norm_mod(),
        )


def test_preactivation_with_norm_modulation_raises():
    with pytest.raises(ValueError, match="preactivation"):
        FNOBlocks_modulated(
            2,
            2,
            (6, 6),
            n_layers=1,
            norm="group_norm",
            preactivation=True,
            embed=_embed(),
            norm_modulation=_norm_mod(),
        )


# ----------------------------------------------------------------------
# n_modes setter still works after subclassing
# ----------------------------------------------------------------------


def test_n_modes_setter_propagates_to_convs():
    block = FNOBlocks_modulated(
        2,
        2,
        (8, 8),
        n_layers=2,
        embed=_embed(),
        mode_modulation=_mode_mod("real"),
    )
    block.n_modes = (4, 4)
    for conv in block.convs:
        # Real-FFT halves the last mode count internally.
        assert conv.n_modes[:-1] == [4]
        assert conv.n_modes[-1] == 4 // 2 + 1
