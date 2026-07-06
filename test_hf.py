import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m")
x = torch.randn(1, 3, 224, 224)
out = model(x)
print(out.keys())
print("last_hidden_state:", out.last_hidden_state.shape)
if hasattr(model.config, "num_register_tokens"):
    print("num_register_tokens:", model.config.num_register_tokens)
else:
    print("No num_register_tokens in config")
