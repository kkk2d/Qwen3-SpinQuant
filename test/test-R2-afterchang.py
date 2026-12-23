python - <<'PY'
import inspect
from train_utils.modeling_qwen3_quant import Qwen3Attention

source = inspect.getsource(Qwen3Attention.forward)

print("R2 = self._get_r2():", source.count("R2 = self._get_r2()"))
print("R2=None:", source.count("R2=None"))
print("R2=R2:", source.count("R2=R2"))

print("\n========== R2 Verification ==========")
for i, line in enumerate(source.splitlines(), 1):
    if "R2" in line:
        print(f"{i:3}: {line.strip()}")
PY
