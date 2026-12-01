import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,
        layer_idx=None,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.expand * self.d_model
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.layer_idx = layer_idx

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            bias=conv_bias,
            **factory_kwargs,
        )
        self.x_proj = nn.Linear(
            self.d_inner,
            self.dt_rank + self.d_state * 2,
            bias=False,
            **factory_kwargs,
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

        dt_init_std = self.dt_rank ** -0.5 * float(dt_scale)
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise ValueError(f"Unsupported dt_init value: {dt_init}")

        dt = torch.exp(
            torch.rand(self.d_inner, device=device, dtype=torch.float32)
            * (math.log(float(dt_max)) - math.log(float(dt_min)))
            + math.log(float(dt_min))
        ).clamp(min=float(dt_init_floor))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt.to(self.dt_proj.bias.dtype))
        self.dt_proj.bias._no_reinit = True

        a = torch.arange(1, self.d_state + 1, device=device, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a.unsqueeze(0).repeat(self.d_inner, 1)))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device, dtype=torch.float32))
        self.D._no_weight_decay = True

    def _selective_scan(self, x, dt, b, c):
        batch, channels, length = x.shape
        state_size = self.d_state
        a = -torch.exp(self.A_log.float()).to(device=x.device)
        skip = self.D.float().to(device=x.device)
        state = torch.zeros(batch, channels, state_size, device=x.device, dtype=torch.float32)
        outputs = []
        block_size = 16

        x = x.float()
        dt = dt.float()
        b = b.float()
        c = c.float()

        for start in range(0, length, block_size):
            end = min(length, start + block_size)
            x_block = x[:, :, start:end]
            dt_block = dt[:, :, start:end]
            b_block = b[:, :, start:end].transpose(1, 2).unsqueeze(1)
            c_block = c[:, :, start:end].transpose(1, 2).unsqueeze(1)

            delta_a = torch.exp(dt_block.unsqueeze(-1) * a.unsqueeze(0).unsqueeze(2))
            delta_b_x = dt_block.unsqueeze(-1) * b_block * x_block.unsqueeze(-1)
            prefix = torch.cumprod(delta_a, dim=2)
            prefix_safe = prefix.clamp_min(1e-20)
            states = prefix * state.unsqueeze(2) + prefix * torch.cumsum(
                delta_b_x / prefix_safe, dim=2
            )
            state = states[:, :, -1, :]
            y = torch.sum(states * c_block, dim=-1) + skip.view(1, -1, 1) * x_block
            outputs.append(y)

        if not outputs:
            return x
        return torch.cat(outputs, dim=-1)

    def forward(self, hidden_states, inference_params=None):
        batch, length, _ = hidden_states.shape
        projected = self.in_proj(hidden_states).transpose(1, 2)
        x, z = projected.chunk(2, dim=1)
        x = self.conv1d(x)[..., :length]
        x = F.silu(x)

        x_dbl = self.x_proj(x.transpose(1, 2))
        dt_low, b, c = torch.split(
            x_dbl,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )
        dt = F.softplus(F.linear(dt_low, self.dt_proj.weight, self.dt_proj.bias)).transpose(1, 2)
        y = self._selective_scan(x, dt, b.transpose(1, 2), c.transpose(1, 2)).to(z.dtype)
        y = y * F.silu(z)
        return self.out_proj(y.transpose(1, 2))


__all__ = ["Mamba"]
