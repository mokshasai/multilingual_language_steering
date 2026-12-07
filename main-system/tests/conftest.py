import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if "vllm" not in sys.modules:
    try:
        import vllm  # noqa: F401
    except ImportError:
        fake = types.ModuleType("vllm")
        fake.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
        fake.SamplingParams = lambda **kw: kw
        sys.modules["vllm"] = fake
