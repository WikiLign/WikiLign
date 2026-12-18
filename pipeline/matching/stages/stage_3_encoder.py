"""Stage 3 helper: HF/ST encoding for sliding-window phrase matching."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

from pipeline.config import PhraseMatchConfig, PhraseMatchDependencies


class PhraseMatchEncoder:
    """Low-level phrase and window encoding (extracted from RelationBasedAligner)."""

    def __init__(self, config: PhraseMatchConfig, deps: PhraseMatchDependencies) -> None:
        self.config = config
        self.deps = deps
        self.hf_tokenizer = deps.hf_tokenizer
        self.hf_model = deps.hf_model

    @staticmethod
    def mean_pooling(
        model_output: torch.Tensor,
        attention_mask: torch.Tensor,
        is_hidden_state: bool = False,
    ) -> torch.Tensor:
        if is_hidden_state:
            token_embeddings = model_output
        else:
            token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )

    def tokenize_string_content_ids(self, string: str) -> torch.Tensor:
        """Tokenize text without special tokens (content tokens only)."""
        return self.hf_tokenizer(
            string,
            padding=False,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0]

    def encode_phrase_embedding(self, phrase: str) -> Tuple[torch.Tensor, int]:
        """Encode a phrase; return (normalized embedding [1, D], content token count)."""
        device = next(self.hf_model.parameters()).device
        encoded_phrase = self.hf_tokenizer(
            str(phrase),
            padding=True,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        )
        encoded_phrase = {k: v.to(device) for k, v in encoded_phrase.items()}

        with torch.inference_mode():
            phrase_output = self.hf_model(**encoded_phrase)
            phrase_mask = encoded_phrase["attention_mask"]

            phrase_special = self.hf_tokenizer.get_special_tokens_mask(
                encoded_phrase["input_ids"][0].detach().cpu().tolist(),
                already_has_special_tokens=True,
            )
            phrase_content_mask = phrase_mask.clone()
            special_mask = torch.tensor(phrase_special, dtype=torch.bool, device=device)
            phrase_content_mask[0, special_mask] = 0

            sliding_window_size = int(phrase_content_mask.sum().item())
            if sliding_window_size <= 0:
                return torch.empty(0, device=device), 0

            phrase_embedding = self.mean_pooling(phrase_output, phrase_content_mask)
            phrase_embedding = F.normalize(phrase_embedding, p=2, dim=1)
            return phrase_embedding, sliding_window_size

    def decode_sliding_windows(
        self,
        str_token_ids: torch.Tensor,
        sliding_window_size: int,
    ) -> List[str]:
        """Decode phrase-length windows (reference non-contextualized HF)."""
        if sliding_window_size <= 0 or len(str_token_ids) < sliding_window_size:
            return []
        windows = str_token_ids.unfold(0, sliding_window_size, 1)
        return [
            self.hf_tokenizer.decode(
                windows[i],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            for i in range(windows.size(0))
        ]

    def encode_window_texts_hf(
        self,
        window_texts: List[str],
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """
        Encode window strings with HF — reference ``phrase_is_matched_non_contextualized``:

        decode(window ids) → tokenize(text) → mean-pool content tokens → L2.

        Each batch is moved to CPU immediately so GPU peak stays near
        model + one batch (avoids holding tens of millions of vectors on GPU
        before ``torch.cat``).
        """
        if not window_texts:
            return torch.empty(0)

        if batch_size is None:
            batch_size = self.config.window_encode_batch_size
        device = next(self.hf_model.parameters()).device
        all_embeddings: List[torch.Tensor] = []

        with torch.inference_mode():
            for start in range(0, len(window_texts), batch_size):
                chunk = window_texts[start : start + batch_size]
                encoded = self.hf_tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    add_special_tokens=True,
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                window_output = self.hf_model(**encoded)
                content_mask = encoded["attention_mask"].clone()
                for row in range(encoded["input_ids"].size(0)):
                    special = self.hf_tokenizer.get_special_tokens_mask(
                        encoded["input_ids"][row].detach().cpu().tolist(),
                        already_has_special_tokens=True,
                    )
                    special_t = torch.tensor(special, dtype=torch.bool, device=device)
                    content_mask[row, special_t] = 0
                window_embeddings = self.mean_pooling(window_output, content_mask)
                window_embeddings = F.normalize(window_embeddings, p=2, dim=1)
                all_embeddings.append(window_embeddings.detach().cpu())

        return torch.cat(all_embeddings, dim=0)

    def max_non_contextualized_similarity(
        self,
        phrase_embedding: torch.Tensor,
        str_token_ids: torch.Tensor,
        sliding_window_size: int,
    ) -> float:
        if sliding_window_size <= 0 or len(str_token_ids) < sliding_window_size:
            return 0.0

        window_texts = self.decode_sliding_windows(str_token_ids, sliding_window_size)
        if not window_texts:
            return 0.0

        # Always HF: reference decode → re-tokenize → content-mask pool
        window_embeddings = self.encode_window_texts_hf(window_texts)
        if window_embeddings.numel() == 0:
            return 0.0
        # Windows are on CPU; align phrase for matmul.
        phrase_vec = phrase_embedding.squeeze(0).detach().to(window_embeddings.device)
        similarities = torch.matmul(window_embeddings, phrase_vec)
        return float(similarities.max().item())

    def phrase_is_matched_contextualized(
        self,
        phrase_embedding: torch.Tensor,
        string: str,
        sliding_window_size: int,
    ) -> float:
        device = phrase_embedding.device
        encoded_str = self.hf_tokenizer(
            string,
            padding=True,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=True,
        )
        encoded_str = {k: v.to(device) for k, v in encoded_str.items()}

        with torch.inference_mode():
            str_output = self.hf_model(**encoded_str)
            str_hidden = str_output.last_hidden_state
            str_mask = encoded_str["attention_mask"]

            str_special = self.hf_tokenizer.get_special_tokens_mask(
                encoded_str["input_ids"][0].detach().cpu().tolist(),
                already_has_special_tokens=True,
            )
            str_content_mask = str_mask.clone()
            special_mask = torch.tensor(str_special, dtype=torch.bool, device=device)
            str_content_mask[0, special_mask] = 0

            valid_positions = torch.where(str_content_mask[0] == 1)[0]
            if valid_positions.numel() < sliding_window_size:
                return 0.0

            valid_hidden = str_hidden[0, valid_positions, :]
            window_hidden = valid_hidden.unfold(0, sliding_window_size, 1).permute(0, 2, 1)
            window_embedding = window_hidden.mean(dim=1)
            window_embedding = F.normalize(window_embedding, p=2, dim=1)

            phrase_vec = phrase_embedding.squeeze(0)
            similarities = torch.matmul(window_embedding, phrase_vec)
            return float(similarities.max().item())
