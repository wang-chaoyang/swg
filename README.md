# Guiding Visual Autoregressive Models through Spectrum Weakening

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2511.22991-b31b1b.svg)](https://arxiv.org/abs/2511.22991)
[![Project Website](https://img.shields.io/badge/🔗-Project_Website-blue.svg)](https://wang-chaoyang.github.io/project/swg/)

**NeurIPS 2026**

<img src="https://wang-chaoyang.github.io/project/swg/static/images/lumina.png" width="95%" alt="Lumina-mGPT results without SWG (top) and with SWG (bottom)">

</div>

Spectrum Weakening Guidance (SWG) is a training-free and condition-free alternative to classifier-free guidance for visual autoregressive models.

## Requirements

```bash
pip install -r requirements.txt
```

## Preparation

Download the checkpoint for the demo you want to run.

| Model | Checkpoint directory |
| --- | --- |
| [NOVA](https://huggingface.co/BAAI/nova-d48w768-sdxl1024) | `data/pretrain/nova/nova-d48w768-sdxl1024` |
| [Lumina-mGPT](https://huggingface.co/Alpha-VLLM/Lumina-mGPT-7B-768) | `data/pretrain/Alpha-VLLM/Lumina-mGPT-7B-768` |

For Lumina-mGPT, also download `text_tokenizer.json`, `vqgan.yaml` and `vqgan.ckpt` from [Meta Chameleon](https://github.com/facebookresearch/chameleon) and place them in `lumina-mgpt/lumina_mgpt/ckpts/chameleon/tokenizer/`.

## Inference

Set `PROMPT` and `SEED` in the corresponding `demo.py`. Leave `PROMPT` empty for unconditional generation. Run either demo from the repository root.

```bash
python nova/demo.py
python lumina-mgpt/demo.py
```

By default, each demo saves `baseline.png` and `swg.png` in its own `outputs/` directory using the same seed.

## Citation

```bibtex
@article{wang2025guiding,
  title={Guiding Visual Autoregressive Models through Spectrum Weakening},
  author={Wang, Chaoyang and Yang, Tianmeng and Tong, Yunhai},
  journal={arXiv preprint arXiv:2511.22991},
  year={2025}
}
```
