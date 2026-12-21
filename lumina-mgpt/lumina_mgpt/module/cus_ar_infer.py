from lumina_mgpt.inference_solver import FlexARInferenceSolver, MultiModalLogitsProcessor, InterleavedTopKLogitsWarper
from transformers.generation.logits_process import LogitsProcessorList
from .wg_logits_processor import LLMImageStartTriggeredUnbatchedWGLogitsProcessor

class CusFlexARInferenceSolver(FlexARInferenceSolver):

    def create_logits_processor(self, cfg=3.0, image_top_k=2000, text_top_k=10, wg_scale=0, wg_mode=None, layers=None):
        logits_processor = LogitsProcessorList()

        cfg_processor = LLMImageStartTriggeredUnbatchedWGLogitsProcessor(
            cfg_scale=cfg,
            model=self.model,
            image_start_token_id=self.item_processor.token2id(self.item_processor.image_start_token),
            image_end_token_id=self.item_processor.token2id(self.item_processor.image_end_token),
            image_next_line_token_id=self.item_processor.token2id(self.item_processor.new_line_token),
            patch_size=32,
            wg_mode=wg_mode,
            wg_scale=wg_scale,
            layers=layers
        )

        candidate_processor = MultiModalLogitsProcessor(
            image_start_token_id=self.item_processor.token2id(self.item_processor.image_start_token),
            image_end_token_id=self.item_processor.token2id(self.item_processor.image_end_token),
            image_next_line_token_id=self.item_processor.token2id(self.item_processor.new_line_token),
            patch_size=32,
            voc_size=self.model.config.vocab_size,
        )

        topk_processor = InterleavedTopKLogitsWarper(
            image_top_k=image_top_k,
            text_top_k=text_top_k,
            image_start_token_id=self.item_processor.token2id(self.item_processor.image_start_token),
            image_end_token_id=self.item_processor.token2id(self.item_processor.image_end_token),
        )

        logits_processor.append(cfg_processor)
        logits_processor.append(candidate_processor)
        logits_processor.append(topk_processor)

        return logits_processor