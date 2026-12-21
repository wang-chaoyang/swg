from pathlib import Path
import torch
from module.reg_t2i_pipe import CusNOVAPipeline, register


MODEL_ID = "data/pretrain/nova/nova-d48w768-sdxl1024"  
PROMPT = ""  
SEED = 10
MODE = "both" 
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def main():
    if MODE not in ("baseline", "swg", "both"):
        raise ValueError('MODE must be "baseline", "swg", or "both".')
    if not torch.cuda.is_available():
        raise RuntimeError("This demo requires a CUDA GPU.")

    pipe = CusNOVAPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, trust_remote_code=True
    ).to("cuda")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    modes = ("baseline", "swg") if MODE == "both" else (MODE,)
    for mode in modes:
        if mode == "swg":
            register(pipe.transformer)

        torch.manual_seed(SEED)
        image = pipe(
            prompt=PROMPT or "",
            guidance_scale=1.0,
            num_inference_steps=64,
            num_diffusion_steps=25,
            swg_scale=3.0 if mode == "swg" else 0.0,
            layers=[8, 9, 10, 11],
            swg_mode="q__pre__0.25-0.5",
        ).images[0]

        path = OUTPUT_DIR / f"{mode}.png"
        image.save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
