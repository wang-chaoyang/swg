import copy
from typing import Optional

import torch
import transformers
from transformers.generation.logits_process import LogitsProcessor

from types import MethodType

from .attn import forward_cus, forward_raw

class LLMImageStartTriggeredUnbatchedWGLogitsProcessor(LogitsProcessor):

    @property
    def do_cfg(self):
        return self.cfg_scale > 1.0
    
    @property
    def do_wg(self):
        return self.wg_scale > 0
    
    def __init__(
        self,
        cfg_scale: float,
        model,
        image_start_token_id,
        image_end_token_id,
        image_next_line_token_id,
        patch_size,
        unconditional_ids: Optional[torch.LongTensor] = None,
        unconditional_attention_mask: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = True,
        wg_scale: float = 0,
        layers = [0],
        wg_mode = None,
    ):
        self.cfg_scale = cfg_scale
        self.wg_scale = wg_scale
        self.layers = layers
        self.wg_mode = wg_mode
        self.model = model
        self.unconditional_context_backup = {
            "input_ids": unconditional_ids,
            "attention_mask": unconditional_attention_mask,
            "use_cache": use_cache,
            "past_key_values": transformers.DynamicCache() if use_cache else None,
            "first_pass": True,
        }
        self.unconditional_context = None

        self.condptb_context = None

        self.nums_image_start_tokens = None

        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.image_next_line_token_id = image_next_line_token_id
        self.image_start_token_id_index = None
        self.patch_size = patch_size
        self.h_latent_dim = None
        self.w_latent_dim = None

    def get_unconditional_logits(self, input_ids, image_start_token_id_index):

        if self.unconditional_context["first_pass"]:
            if self.unconditional_context["input_ids"] is None:
                self.unconditional_context["input_ids"] = input_ids[:, image_start_token_id_index:]
            if self.unconditional_context["attention_mask"] is None:
                self.unconditional_context["attention_mask"] = torch.ones_like(
                    self.unconditional_context["input_ids"], dtype=torch.long
                )
            input_ids = self.unconditional_context["input_ids"]
            attention_mask = self.unconditional_context["attention_mask"]
            self.unconditional_context["first_pass"] = False
        else:
            attention_mask = torch.cat(
                [
                    self.unconditional_context["attention_mask"],
                    torch.ones_like(input_ids[:, -1:], dtype=torch.long),
                ],
                dim=1,
            )
            if not self.unconditional_context["use_cache"]:
                input_ids = torch.cat([self.unconditional_context["input_ids"], input_ids[:, -1:]], dim=1)
            else:
                input_ids = input_ids[:, -1:]
            self.unconditional_context["input_ids"] = input_ids
            self.unconditional_context["attention_mask"] = attention_mask

        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            use_cache=self.unconditional_context["use_cache"],
            past_key_values=self.unconditional_context["past_key_values"],
        )
        self.unconditional_context["past_key_values"] = out.get("past_key_values", None)

        return out.logits
    
    def hook_attn(self, n_text=0):
        for i, blk in enumerate(self.model.model.layers):
            if i in self.layers:
                blk.self_attn.forward = MethodType(forward_cus,blk.self_attn)
                blk.self_attn.wg_mode = self.wg_mode
                blk.self_attn.n_text = n_text


    def remove_attn(self):
        for i, blk in enumerate(self.model.model.layers):
            blk.self_attn.forward = MethodType(forward_raw,blk.self_attn)


    def get_cond_logits_ptb(self, input_ids, image_start_token_id_index):

        if self.condptb_context["first_pass"]:
            if self.condptb_context["input_ids"] is None:
                self.condptb_context["input_ids"] = input_ids
            if self.condptb_context["attention_mask"] is None:
                self.condptb_context["attention_mask"] = torch.ones_like(
                    self.condptb_context["input_ids"], dtype=torch.long
                )
            input_ids = self.condptb_context["input_ids"]
            attention_mask = self.condptb_context["attention_mask"]
            self.condptb_context["first_pass"] = False
        else:
            attention_mask = torch.cat(
                [
                    self.condptb_context["attention_mask"],
                    torch.ones_like(input_ids[:, -1:], dtype=torch.long),
                ],
                dim=1,
            )
            if not self.condptb_context["use_cache"]:
                input_ids = torch.cat([self.condptb_context["input_ids"], input_ids[:, -1:]], dim=1)
            else:
                input_ids = input_ids[:, -1:]
            self.condptb_context["input_ids"] = input_ids
            self.condptb_context["attention_mask"] = attention_mask

        self.hook_attn(image_start_token_id_index)
        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            use_cache=self.condptb_context["use_cache"],
            past_key_values=self.condptb_context["past_key_values"],
        )

        self.remove_attn()

        self.condptb_context["past_key_values"] = out.get("past_key_values", None)

        return out.logits

    def __call__(self, input_ids, scores):

        num_image_start_tokens = (input_ids[0] == self.image_start_token_id).sum()
        num_image_end_tokens = (input_ids[0] == self.image_end_token_id).sum()

        if num_image_start_tokens == num_image_end_tokens:
            self.h_latent_dim, self.w_latent_dim = None, None
            self.image_start_token_id_index = None
            self.unconditional_context = None
            return scores

        elif num_image_start_tokens == num_image_end_tokens + 1:
            if self.image_start_token_id_index is None:
                self.image_start_token_id_index = torch.where(input_ids[0] == self.image_start_token_id)[0][-1].item()
            new_token_num = len(input_ids[0][self.image_start_token_id_index + 1 :])
            if new_token_num >= 2:
                if self.h_latent_dim is None or self.w_latent_dim is None:
                    h_grids, w_grids = (
                        input_ids[0][self.image_start_token_id_index + 1] - 8804,
                        input_ids[0][self.image_start_token_id_index + 2] - 8804,
                    )
                    self.h_latent_dim, self.w_latent_dim = h_grids * 2, w_grids * 2

                if self.unconditional_context is None:
                    self.unconditional_context = copy.deepcopy(self.unconditional_context_backup)

                    self.condptb_context = copy.deepcopy(self.unconditional_context_backup)

                if not self.do_cfg and not self.do_wg:
                    return scores

                elif self.do_cfg and not self.do_wg:
                    unconditional_logits = self.get_unconditional_logits(input_ids, self.image_start_token_id_index)[:, -1]
                    scores_processed = self.cfg_scale * (scores - unconditional_logits) + unconditional_logits
                    return scores_processed
                
                elif not self.do_cfg and self.do_wg:
                    cond_logits_ptb = self.get_cond_logits_ptb(input_ids, self.image_start_token_id_index)[:, -1]
                    scores_processed = scores + self.wg_scale * (scores - cond_logits_ptb)
                    return scores_processed
                
                elif self.do_cfg and self.do_wg:
                    unconditional_logits = self.get_unconditional_logits(input_ids, self.image_start_token_id_index)[:, -1]
                    cond_logits_ptb = self.get_cond_logits_ptb(input_ids, self.image_start_token_id_index)[:, -1]
                    scores_processed = scores + self.wg_scale * (scores - cond_logits_ptb) + (self.cfg_scale-1) * (scores - unconditional_logits)
                    return scores_processed
                
                else:
                    raise NotImplementedError("")

        else:
            print("Something wrong in the decoding process.")

        return scores

