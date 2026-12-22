qlayers = quant_utils.find_qlayers(model)

print("\n========== Online Hadamard Check ==========")

for name, layer in qlayers.items():
    if "down_proj" in name:
        print(
            name,
            "online_full_had =", layer.online_full_had,
            "K =", layer.K,
            "had_K is None =", layer.had_K is None
        )

print("===========================================\n")
