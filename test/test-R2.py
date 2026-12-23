cd /home/xa00428/paper/spinquant-qwen3/SpinQuant

python - <<'PY'
import inspect
from train_utils.modeling_qwen3_quant import Qwen3Attention

source = inspect.getsource(Qwen3Attention.forward).splitlines()

for i, line in enumerate(source):
    if "R2" in line:
        start = max(0, i - 5)
        end = min(len(source), i + 6)

        print("\n" + "=" * 55)
        for j in range(start, end):
            print(f"{j+1:3}: {source[j]}")
PY
