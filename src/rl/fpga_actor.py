"""Fixed-point reference and memory layout for a small three-layer actor."""
from pathlib import Path

import numpy as np

INPUT_SCALE = 16
ACTION_SCALE = 128
TANH_ROM = np.rint(127 * np.tanh(np.arange(129) / 32)).astype(np.int32)


def quantize_obs(obs):
    return np.rint(np.clip(obs, -5., 5.) * INPUT_SCALE).astype(np.int32)


def rounded_shift(value, shift):
    # Half away from zero. Keep this identical to the RTL.
    return np.sign(value) * ((np.abs(value) + (1 << (shift - 1))) >> shift) if shift else value


class FixedActor:
    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def from_float(cls, weights, biases):
        layers = []
        for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            source_bits = 4 if i == 0 else 7
            target_bits = 7 if i == 2 else 5
            peak = float(np.max(np.abs(weight)))
            bits = min(22, int(np.floor(np.log2(127 / max(peak, 1e-6)))))
            bits = max(target_bits - source_bits, bits)
            fine = source_bits + bits
            w = np.clip(np.rint(weight * 2.**bits), -127, 127).astype(np.int32)
            b = np.rint(bias * 2.**fine).astype(np.int64)
            bound = np.abs(b) + 128 * np.abs(w.astype(np.int64)).sum(axis=1)
            if np.any(bound >= (1 << 30)):
                raise ValueError("Fixed-point accumulator exceeds its safety margin")
            layers.append((w, b.astype(np.int32), fine - target_bits))
        return cls(layers)

    def integer(self, input_codes):
        x = np.asarray(input_codes, dtype=np.int32)
        for i, (w, b, shift) in enumerate(self.layers):
            x = rounded_shift(x @ w.T + b, shift)
            if i == 2:
                x = np.clip(x, -127, 127)
            else:
                x = np.sign(x) * TANH_ROM[np.minimum(np.abs(x), 128)]
        return x

    def predict(self, obs):
        return self.integer(quantize_obs(obs)).astype(np.float32) / ACTION_SCALE

    def export(self, folder):
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        np.savez(path / "fixed_actor.npz", **{
            key + str(i): value for i, layer in enumerate(self.layers)
            for key, value in zip(("w", "b", "s"), layer, strict=True)})

        def write(name, values, digits):
            mask = (1 << (4 * digits)) - 1
            (path / name).write_text("".join(
                f"{int(value) & mask:0{digits}x}\n" for value in values), encoding="ascii")

        write("weights.hex", np.concatenate([w.ravel() for w, _, _ in self.layers]), 2)
        write("biases.hex", np.concatenate([b for _, b, _ in self.layers]), 8)
        write("tanh.hex", TANH_ROM, 2)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls([(data[f"w{i}"], data[f"b{i}"], int(data[f"s{i}"])) for i in range(3)])
