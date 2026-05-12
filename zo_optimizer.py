"""
zo_optimizer.py - Random Subspace SPSA + Multi-Scale + Cosine LR + EMA + Rollback.
"""

from __future__ import annotations
from typing import Callable
import math
import torch
import torch.nn as nn


class ZeroOrderOptimizer:

    def __init__(
            self,
            model: nn.Module,

            lr_bias: float = 1e-3,  # Макро-шаг для смещений
            lr_z: float = 1e-5,  # Микро-шаг для весов (subspace)
            eps_bias: float = 1e-2,  # Заметное возмущение для bias
            eps_z: float = 1e-4,  # Сингулярное возмущение для весов

            subspace_dim: int = 10,
            n_samples: int = 8,  # Усреднение SPSA
            ema_decay: float = 0.99,  # Очень сильное сглаживание
            total_steps: int = 256,
    ) -> None:
        self.model = model
        self.lr_bias = lr_bias
        self.lr_z = lr_z
        self.eps_bias = eps_bias
        self.eps_z = eps_z
        self.subspace_dim = subspace_dim
        self.n_samples = n_samples
        self.ema_decay = ema_decay
        self.total_steps = total_steps

        self.step_count = 0        # Счетчик успешных шагов (для математики Adam и LR)
        self.global_step_count = 0 # Счетчик всех вызовов step() (чтобы знать, когда финал)

        self.layer_names: list[str] = ["fc.weight", "fc.bias"]

        named = dict(model.named_parameters())
        w, b = named["fc.weight"], named["fc.bias"]
        self.weight_shape = w.shape
        self.weight_dim = w.numel()
        self.bias_dim = b.numel()

        # Фиксируем случайную проекцию P: (51200, d)
        torch.manual_seed(42)
        P_raw = torch.randn(self.weight_dim, subspace_dim, device=w.device)
        P_raw = P_raw / P_raw.norm(dim=0, keepdim=True)
        self.P = P_raw

        self.z = torch.zeros(subspace_dim, device=w.device)
        self._W0 = w.data.clone()

        # Adam moments (раздельные для z и bias)
        self._m_z = torch.zeros(subspace_dim, device=w.device)
        self._v_z = torch.zeros(subspace_dim, device=w.device)
        self._m_b = torch.zeros(self.bias_dim, device=b.device)
        self._v_b = torch.zeros(self.bias_dim, device=b.device)
        self._b1, self._b2, self._ae = 0.9, 0.999, 1e-8

        # EMA state
        self._ema_z = self.z.clone()
        self._ema_bias = b.data.clone()


    def _cosine_lr(self, base_lr: float) -> float:
        t, T = self.step_count, max(self.total_steps, 1)
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * t / T))


    def _set_weight(self, z: torch.Tensor) -> None:
        delta = (self.P @ z).reshape(self.weight_shape)
        dict(self.model.named_parameters())["fc.weight"].data.copy_(self._W0 + delta)


    def _set_bias(self, b: torch.Tensor) -> None:
        dict(self.model.named_parameters())["fc.bias"].data.copy_(b)

    def _get_bias(self) -> torch.Tensor:
        return dict(self.model.named_parameters())["fc.bias"].data.clone()


    def _spsa_grad(self, loss_fn: Callable[[], float],
                   z: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        accum_z = torch.zeros(self.subspace_dim, device=z.device)
        accum_b = torch.zeros(self.bias_dim, device=bias.device)

        for _ in range(self.n_samples):
            delta_z = torch.randint(0, 2, (self.subspace_dim,), device=z.device).float() * 2 - 1
            delta_b = torch.randint(0, 2, (self.bias_dim,), device=bias.device).float() * 2 - 1

            # f+
            self._set_weight(z + self.eps_z * delta_z)
            self._set_bias(bias + self.eps_bias * delta_b)
            fp = loss_fn()

            # f−
            self._set_weight(z - self.eps_z * delta_z)
            self._set_bias(bias - self.eps_bias * delta_b)
            fm = loss_fn()

            # Restore
            self._set_weight(z)
            self._set_bias(bias)

            accum_z.add_((fp - fm) / (2.0 * self.eps_z) * delta_z)
            accum_b.add_((fp - fm) / (2.0 * self.eps_bias) * delta_b)

        return accum_z / self.n_samples, accum_b / self.n_samples


    def _adam_update(self, grad: torch.Tensor, m: torch.Tensor, v: torch.Tensor, lr: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Вычисляем новые моменты, НЕ перезаписывая старые (чтобы легко откатиться)
        t = self.step_count + 1
        m_new = self._b1 * m + (1 - self._b1) * grad
        v_new = self._b2 * v + (1 - self._b2) * grad * grad
        m_hat = m_new / (1 - self._b1 ** t)
        v_hat = v_new / (1 - self._b2 ** t)
        update = lr * m_hat / (v_hat.sqrt() + self._ae)

        return update, m_new, v_new


    def step(self, loss_fn: Callable[[], float]) -> float:
        self.global_step_count += 1

        lr_z_cur = self._cosine_lr(self.lr_z)
        lr_b_cur = self._cosine_lr(self.lr_bias)

        z_cur = self.z.clone()
        b_cur = self._get_bias()

        with torch.no_grad():
            loss_before = loss_fn()

        # Gradient estimate
        grad_z, grad_b = self._spsa_grad(loss_fn, z_cur, b_cur)

        # Adam step (получаем кандидатов на обновление)
        update_z, m_z_new, v_z_new = self._adam_update(grad_z, self._m_z, self._v_z, lr_z_cur)
        update_b, m_b_new, v_b_new = self._adam_update(grad_b, self._m_b, self._v_b, lr_b_cur)

        z_new = z_cur - update_z
        b_new = b_cur - update_b

        # Apply candidate
        self._set_weight(z_new)
        self._set_bias(b_new)

        with torch.no_grad():
            loss_after = loss_fn()

        # Greedy Rollback
        if loss_after > loss_before:
            # Шаг неудачный: откатываем веса обратно
            self._set_weight(z_cur)
            self._set_bias(b_cur)
        else:
            # Шаг удачный: сохраняем новые веса, применяем новые моменты Adam
            self.z = z_new
            self._m_z, self._v_z = m_z_new, v_z_new
            self._m_b, self._v_b = m_b_new, v_b_new
            self.step_count += 1

        # EMA update (подтягиваем EMA к текущим лучшим весам)
        z_acc = self.z
        b_acc = self._get_bias()
        d_ema = 1.0 - self.ema_decay
        self._ema_z = self.ema_decay * self._ema_z + d_ema * z_acc
        self._ema_bias = self.ema_decay * self._ema_bias + d_ema * b_acc

        # Если это самый последний шаг бюджета, то применяем сглаженные EMA веса
        if self.global_step_count >= self.total_steps:
            print("\n[ZO] Applying EMA weights for final evaluation...")
            self._set_weight(self._ema_z)
            self._set_bias(self._ema_bias)

        return float(loss_before)