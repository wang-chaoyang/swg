import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "lumina_mgpt"))

from lumina_mgpt.module.cus_ar_infer import CusFlexARInferenceSolver


MODEL_ID = "data/pretrain/Alpha-VLLM/Lumina-mGPT-7B-768"
PROMPT = ""
SEED = 16
MODE = "both"
OUTPUT_DIR = ROOT / "outputs"


def main():
    if MODE not in ("baseline", "swg", "both"):
        raise ValueError('MODE must be "baseline", "swg", or "both".')
    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA GPU.")

    solver = CusFlexARInferenceSolver(
        model_path=MODEL_ID, precision="bf16", target_size=768
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    question = f"Generate an image of 768x768 according to the following prompt:\n{PROMPT}"
    
    modes = ("baseline", "swg") if MODE == "both" else (MODE,)
    for mode in modes:
        processor = solver.create_logits_processor(
            cfg=1.0,
            image_top_k=2000,
            text_top_k=10,
            wg_scale=2.0 if mode == "swg" else 0.0,
            wg_mode="q__pre__0.25-0.5",
            layers=[4, 5, 6, 7],
        )

        torch.manual_seed(SEED)
        _, images = solver.generate(
            images=[],
            qas=[[question, None]],
            max_gen_len=8192,
            temperature=1.0,
            logits_processor=processor,
        )

        if not images:
            raise RuntimeError(f"No image generated in {mode} mode.")

        path = OUTPUT_DIR / f"{mode}.png"
        images[0].save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()