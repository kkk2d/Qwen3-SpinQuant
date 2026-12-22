import torch

path = "你的R.bin路径"

R_dict = torch.load(path, map_location="cpu")

print("Number of matrices:", len(R_dict))

for name, R in R_dict.items():

    print("\nMatrix:", name)
    print("Shape:", tuple(R.shape))
    print("Dtype:", R.dtype)

    R = R.double()

    I = torch.eye(R.shape[0], dtype=torch.float64)

    orth_error = torch.norm(
        R.T @ R - I
    ).item()

    max_error = torch.max(
        torch.abs(R.T @ R - I)
    ).item()

    print("Orthogonality Frobenius error:", orth_error)
    print("Orthogonality max error:", max_error)
    print("Min:", R.min().item())
    print("Max:", R.max().item())
    print("Mean:", R.mean().item())
    print("Std:", R.std().item())
