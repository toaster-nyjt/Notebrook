import os
from pathlib import Path

# Beat This! (the tempo step, and inside MuScriptor) looks for its model in PyTorch's cache, by default in the user's folder: keep it with the other models
os.environ["TORCH_HOME"] = str(Path(__file__).resolve().parents[1] / "models" / "torch")
