import torch
import torch.nn as nn
import numpy as np

from diffnext.pipelines.nova.pipeline_nova import NOVAPipeline, NOVAPipelineOutput
from diffnext.models.transformers.transformer_3d import Transformer3DModel
from diffnext.models.guidance_scaler import GuidanceScaler

from einops import rearrange
from typing import Dict
from types import MethodType
from .cfft import filter_qkv

class CusGuidanceScaler(GuidanceScaler):

    def __init__(self, swg_scale=0, **kwargs):
        super().__init__(**kwargs)
        self.swg_scale = swg_scale

    @property
    def do_cfg(self):
        return self.guidance_scale > 1.0
    
    @property
    def do_swg(self):
        return self.swg_scale > 0

    def expand(self, x: torch.Tensor, padding: torch.Tensor = None) -> torch.Tensor:
  
        num = 1
        if self.swg_scale > 0:
            num += 1
        if self.guidance_scale > 1:
            num += 1
            if self.extra_pass:
                num += 1
        
        x = torch.stack([x] * num)

        if self.image_guidance_scale and padding is not None:
            x[1] = padding

        return x.flatten(0, 1)


    def scale(self, x: torch.Tensor) -> torch.Tensor:
        
        if self.image_guidance_scale or self.spatiotemporal_guidance_scale:
            raise ValueError("invalid operation!")

        if not self.do_cfg and not self.do_swg:
            out = x
        elif self.do_cfg and not self.do_swg:
            cond, uncond = x.chunk(2)
            out = uncond.add_(cond.sub(uncond).mul_(self.guidance_scale))
            out = self.renorm(out, cond)
        elif not self.do_cfg and self.do_swg:
            cond, cond_ptb = x.chunk(2)
            out = cond + self.swg_scale*(cond-cond_ptb)
        else:
            cond, uncond, cond_ptb = x.chunk(3)
            out = cond + self.swg_scale*(cond-cond_ptb) + (self.guidance_scale-1)*(cond-uncond)
            assert self.guidance_renorm>=1
        
        return out

def split(x, do_cfg):
    if not do_cfg:
        x_raw, x_ptb = x.chunk(2)
    else:
        x0, x1, x_ptb = x.chunk(3)
        x_raw = torch.concat([x0,x1],0)
    return x_raw, x_ptb




def prefilter(x, do_cfg):
    assert x.ndim==4
    b,h,q,c = x.shape
    x = rearrange(x,'b h q c -> b q (h c)')
    x_raw, x_ptb = split(x, do_cfg)
    return x_raw, x_ptb, h

def postfilter(x_raw, x_ptb, h):
    x = torch.concat([x_raw, x_ptb],0)
    x = rearrange(x, 'b q (h c) -> b h q c',h=h)
    return x

def pack_fft(q, k, v, do_cfg, mode, n_pre=1024):

    q_raw, q_ptb, qh = prefilter(q, do_cfg)
    k_raw, k_ptb, kh = prefilter(k, do_cfg)
    v_raw, v_ptb, vh = prefilter(v, do_cfg)

    q_ptb ,k_ptb ,v_ptb = filter_qkv(q_ptb, k_ptb, v_ptb, mode, n_pre)

    q = postfilter(q_raw, q_ptb, qh)
    k = postfilter(k_raw, k_ptb, kh)
    v = postfilter(v_raw, v_ptb, vh)
    
    return q, k, v


def attn_forward(self, x) -> torch.Tensor:
    qkv_shape = [-1, x.size(1), 3, self.num_heads, self.head_dim]
    q, k, v = self.qkv(x).view(qkv_shape).permute(2, 0, 3, 1, 4).unbind(dim=0)
    q, k = (self.pe_func(q), self.pe_func(k)) if self.pe_func else (q, k)
    if self.cache_kv is not None and self.cache_kv:
        if isinstance(self.cache_kv, list):
            k = self.cache_kv[0] = torch.cat([self.cache_kv[0], k], dim=2)
            v = self.cache_kv[1] = torch.cat([self.cache_kv[1], v], dim=2)
        else:
            self.cache_kv = [k, v]
    if self.flex_attn and self.flex_attn.offsets:
        return self.proj(self.flex_attn(q, k, v).transpose(1, 2).flatten(2))

    q, k, v = pack_fft(q, k, v, self.do_cfg, self.swg_mode)
    o = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=self.attn_mask)

    return self.proj(o.transpose(1, 2).flatten(2))




@torch.inference_mode()
def generate_frame(self, states: Dict, inputs: Dict):
    """Generate a batch of frames."""

    @torch.no_grad()
    def denoise(z, x, guidance_scaler, generator=None, pred_ids=None) -> torch.Tensor:
        """Run diffusion denoising process."""
        self.sample_scheduler._step_index = None  # Reset counter.
        for t in self.sample_scheduler.timesteps:
            z, pred_ids = guidance_scaler.maybe_disable(t, z, pred_ids)
            timestep = torch.as_tensor(t, device=x.device).expand(z.shape[0])
            model_pred = self.image_decoder(guidance_scaler.expand(x), timestep, z, pred_ids)
            model_pred = guidance_scaler.scale(model_pred)
            model_pred = self.image_encoder.patch_embed.unpatchify(model_pred)
            x = self.sample_scheduler.step(model_pred, t, x, generator=generator).prev_sample
        return self.image_encoder.patch_embed.patchify(x)

    guidance_scaler = CusGuidanceScaler(**inputs)   
    generator = self.mask_embed.generator = inputs.get("generator", None)
    all_num_preds = [_ for _ in inputs["num_preds"] if _ > 0]
    c, x, self.mask_embed.mask = states["c"], states["x"].zero_(), None
    pos = self.image_pos_embed.get_pos(1, c.size(0)) if self.image_pos_embed else None
    for i, num_preds in enumerate(self.progress_bar(all_num_preds, inputs.get("tqdm2", False))):
        guidance_scaler.decay_guidance_scale((i + 1) / len(all_num_preds))
        z = self.mask_embed(self.image_encoder.patch_embed(x))
        pred_mask, pred_ids = self.mask_embed.get_pred_mask(num_preds)
        pred_ids = guidance_scaler.expand(pred_ids)
        prev_ids = prev_ids if i else pred_ids.new_empty((pred_ids.size(0), 0, 1))
        z = self.image_encoder(guidance_scaler.expand(z), c, prev_ids, pos=pos)
        prev_ids = torch.cat([prev_ids, pred_ids], dim=1)
        states["noise"].normal_(generator=generator)
        sample = denoise(z, states["noise"], guidance_scaler, generator, pred_ids)
        x.add_(self.image_encoder.patch_embed.unpatchify(sample.mul_(pred_mask)))


@torch.inference_mode()
def generate_video(self, inputs: Dict):
    """Generate a batch of videos."""
    guidance_scaler = CusGuidanceScaler(**inputs)
    max_latent_length = inputs.get("max_latent_length", 1)
    self.sample_scheduler.set_timesteps(inputs.get("num_diffusion_steps", 25))
    states = {"x": inputs["x"], "noise": inputs["x"].clone()}
    latents, self.mask_embed.pred_ids, time_pos = inputs.get("latents", []), None, []
    if self.image_pos_embed:  # RoPE.
        time_pos = self.video_pos_embed.get_pos(max_latent_length).chunk(max_latent_length, 1)
    else:  # Absolute PE, which will be deprecated in the future.
        time_embed = self.video_pos_embed.get_time_embed(max_latent_length)
    inputs["c"] = guidance_scaler.expand_text(inputs["c"])
    self.video_encoder.enable_kvcache(max_latent_length > 1)
    for states["t"] in self.progress_bar(range(max_latent_length), inputs.get("tqdm1", True)):
        pos = time_pos[states["t"]] if time_pos else None
        c = self.video_encoder.patch_embed(states["x"])
        c.__setitem__(slice(None), self.mask_embed.bos_token) if states["t"] == 0 else c
        c = self.video_pos_embed(c.add_(time_embed[states["t"]])) if not time_pos else c
        c = guidance_scaler.expand(c, padding=self.mask_embed.bos_token)
        c = states["c"] = self.video_encoder(c, None if states["t"] else inputs["c"], pos=pos)
        if not isinstance(self.video_encoder.mixer, torch.nn.Identity):
            states["c"] = self.video_encoder.mixer(states["*"], c) if states["t"] else c
            states["*"] = states["*"] if states["t"] else states["c"]
        if states["t"] == 0 and latents:
            states["x"].copy_(latents[-1])
        else:
            self.generate_frame(states, inputs)
            latents.append(states["x"].clone())
    self.video_encoder.enable_kvcache(False)


class CusNOVAPipeline(NOVAPipeline):

    @property
    def do_cfg(self):
        return self.guidance_scale > 1.0
    
    @property
    def do_swg(self):
        return self.swg_scale > 0

    @torch.no_grad()
    def __call__(
        self,
        prompt=None,
        num_inference_steps=64,
        num_diffusion_steps=25,
        max_latent_length=1,
        guidance_scale=1,
        swg_scale = 0,
        guidance_trunc=0,
        guidance_renorm=1,
        image_guidance_scale=0,
        spatiotemporal_guidance_scale=0,
        flow_shift=None,
        motion_flow=5,
        negative_prompt=None,
        image=None,
        num_images_per_prompt=1,
        generator=None,
        latents=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        disable_progress_bar=False,
        output_type="pil",
        layers=[0,1,2,3,4,5,6,7],
        swg_mode = None,
        **kwargs,
    ) -> NOVAPipelineOutput:
        
        self.swg_scale = swg_scale
        self.swg_mode = swg_mode
        self.guidance_scale = guidance_scale
        self.scheduler.set_shift(flow_shift) if flow_shift else None
        inputs = {"generator": generator, **locals()}
        num_patches = int(np.prod(self.transformer.config.image_base_size))
        mask_ratios = np.cos(0.5 * np.pi * np.arange(num_inference_steps + 1) / num_inference_steps)
        mask_length = np.round(mask_ratios * num_patches).astype("int64")
        inputs["num_preds"] = mask_length[:-1] - mask_length[1:]
        inputs["tqdm1"] = max_latent_length > 1 and not disable_progress_bar
        inputs["tqdm2"] = max_latent_length == 1 and not disable_progress_bar
        inputs["prompt"] = self.encode_prompt(**dict(_ for _ in inputs.items() if "prompt" in _[0]))
        inputs["latents"] = self.prepare_latents(image, num_images_per_prompt, generator, latents)
        inputs["batch_size"] = len(inputs["prompt"]) // (2 if guidance_scale > 1 else 1)
        inputs["motion_flow"] = [motion_flow] * inputs["batch_size"]

        if self.do_cfg:
            prompt_cond, prompt_uncond = inputs["prompt"].chunk(2)
        else:
            prompt_cond = inputs["prompt"]
        
        if self.do_swg and self.do_cfg:
            inputs["prompt"] = torch.concat([prompt_cond, prompt_uncond, prompt_cond], 0)
        elif self.do_swg and not self.do_cfg:
            inputs["prompt"] = torch.concat([prompt_cond, prompt_cond], 0)
        elif not self.do_swg and self.do_cfg:
            inputs["prompt"] = torch.concat([prompt_cond, prompt_uncond], 0)
        elif not self.do_swg and not self.do_cfg:
            inputs["prompt"] = prompt_cond
        else:
            raise ValueError("unknown input!!!")
        
        if self.do_swg:
            self.hook_image_attn(layers)

        _, outputs = inputs.pop("self"), self.transformer(inputs)
        if output_type != "latent":
            outputs["x"] = self.image_processor.decode_latents(self.vae, outputs["x"])
        output_name = {4: "images", 5: "frames"}[len(outputs["x"].shape)]
        outputs["x"] = self.image_processor.postprocess(outputs["x"], output_type)
        return NOVAPipelineOutput(**{output_name: outputs["x"]})


    def hook_image_attn(self, layers):
        for idx, block in enumerate(self.transformer.image_encoder.blocks):
            if idx in layers:
                block.attn.forward = MethodType(attn_forward, block.attn)
                block.attn.do_cfg = self.do_cfg
                block.attn.swg_mode = self.swg_mode


def register(transformer:Transformer3DModel):

    transformer.generate_frame = MethodType(generate_frame, transformer)
    transformer.generate_video = MethodType(generate_video, transformer)