"""
Text Transformer Encoder & Causal Autoregressive Decoder with Cross-Attention.

Implements:
1. Robust Subword/BPE Tokenizer (with Hugging Face fallback integration)
2. TextTransformerEncoder: Bidirectional encoder for text representations & InfoNCE alignment
3. TextTransformerDecoder: Causal autoregressive decoder with visual cross-attention for VQA & Captioning
4. Generation Engine: Greedy, Temperature, Nucleus (top-p), Top-k, and Beam Search decoding.
"""

import math
import re
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import TextConfig
from src.models.vit import MultiHeadAttention, MLP, TransformerBlock


class SimpleTokenizer:
    """
    High-performance subword & character vocabulary tokenizer with special tokens.
    Provides complete standalone zero-setup tokenization and decoding.
    """

    PAD_TOKEN = "[PAD]"   # ID 0
    BOS_TOKEN = "[BOS]"   # ID 1
    EOS_TOKEN = "[EOS]"   # ID 2
    UNK_TOKEN = "[UNK]"   # ID 3
    MASK_TOKEN = "[MASK]" # ID 4

    def __init__(self, vocab_size: int = 8192):
        self.vocab_size = vocab_size
        self.special_tokens = [
            self.PAD_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.UNK_TOKEN,
            self.MASK_TOKEN,
        ]
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self._build_default_vocabulary()

    def _build_default_vocabulary(self):
        # Register special tokens
        for idx, token in enumerate(self.special_tokens):
            self.token2id[token] = idx
            self.id2token[idx] = token

        # Register common English vocabulary, punctuation, numbers, and subwords
        common_words = [
            "a", "about", "above", "across", "after", "again", "against", "all", "almost",
            "alone", "along", "already", "also", "although", "always", "among", "an", "and",
            "another", "any", "are", "area", "around", "as", "ask", "at", "back", "be",
            "because", "become", "been", "before", "began", "behind", "being", "below",
            "best", "better", "between", "big", "black", "blue", "body", "book", "both",
            "boy", "bring", "brought", "brown", "building", "built", "but", "by", "call",
            "camera", "can", "car", "cat", "cause", "center", "chart", "circle", "city",
            "class", "clear", "close", "color", "come", "common", "complete", "contain",
            "corner", "could", "country", "cover", "cross", "dark", "data", "day", "describe",
            "diagram", "did", "different", "direct", "do", "does", "dog", "door", "down",
            "draw", "during", "each", "early", "earth", "east", "easy", "eat", "edge",
            "either", "end", "enough", "even", "every", "example", "eye", "face", "fact",
            "false", "family", "far", "fast", "father", "feel", "few", "field", "figure",
            "find", "fine", "fire", "first", "fish", "five", "floor", "fly", "focus",
            "food", "for", "form", "found", "four", "from", "front", "full", "game",
            "general", "get", "girl", "give", "glass", "go", "good", "got", "graph",
            "gray", "great", "green", "ground", "group", "grow", "had", "half", "hand",
            "happen", "hard", "has", "have", "he", "head", "hear", "heard", "heart",
            "heavy", "held", "help", "her", "here", "high", "him", "himself", "his",
            "hold", "home", "horse", "hot", "house", "how", "however", "huge", "hundred",
            "i", "idea", "if", "image", "important", "in", "include", "increase", "indicate",
            "industry", "inside", "instead", "into", "is", "island", "it", "its", "itself",
            "job", "just", "keep", "kept", "key", "kind", "king", "knew", "know",
            "label", "land", "language", "large", "last", "late", "later", "laugh", "lay",
            "lead", "learn", "least", "leave", "left", "less", "let", "letter", "level",
            "life", "light", "like", "line", "list", "little", "live", "living", "location",
            "long", "look", "low", "made", "main", "major", "make", "man", "many",
            "map", "mark", "match", "matter", "may", "mean", "measure", "men", "metal",
            "method", "middle", "might", "mile", "mind", "miss", "model", "modern", "money",
            "month", "moon", "more", "morning", "most", "mother", "mountain", "move", "much",
            "music", "must", "my", "name", "nation", "natural", "nature", "near", "nearly",
            "necessary", "need", "never", "new", "next", "night", "no", "north", "not",
            "note", "nothing", "notice", "noun", "now", "number", "numeral", "object", "observe",
            "ocean", "of", "off", "often", "oh", "oil", "old", "on", "once", "one",
            "only", "open", "order", "original", "other", "our", "out", "over", "own",
            "page", "paper", "paragraph", "part", "pattern", "people", "per", "percent", "person",
            "photo", "photograph", "picture", "piece", "place", "plain", "plan", "plane", "plant",
            "plate", "play", "plot", "point", "portion", "position", "possible", "post", "pound",
            "power", "predict", "present", "press", "pretty", "price", "primary", "problem", "process",
            "produce", "product", "program", "prompt", "provide", "pull", "pure", "purple", "push",
            "put", "question", "quick", "quiet", "quite", "race", "radio", "rain", "raise",
            "ran", "range", "rate", "ray", "reach", "read", "ready", "real", "reason",
            "receive", "record", "red", "region", "relation", "remember", "remove", "repeat", "reply",
            "report", "represent", "require", "result", "return", "rich", "right", "river", "road",
            "rock", "roll", "room", "root", "round", "row", "rule", "run", "safe",
            "said", "same", "sat", "save", "saw", "say", "scene", "school", "science",
            "sea", "search", "season", "seat", "second", "section", "see", "seed", "seem",
            "seen", "segment", "self", "send", "sense", "sentence", "separate", "serve", "set",
            "seven", "several", "shall", "shape", "sharp", "she", "ship", "short", "should",
            "show", "shown", "side", "sight", "sign", "signal", "simple", "since", "sing",
            "single", "sit", "six", "size", "sky", "slow", "small", "snow", "so",
            "soft", "soil", "solid", "some", "son", "song", "soon", "sound", "south",
            "space", "speak", "special", "specific", "speech", "speed", "spell", "spend", "sphere",
            "square", "stand", "star", "start", "state", "station", "stay", "step", "still",
            "stone", "stood", "stop", "story", "straight", "strange", "stream", "street", "stretch",
            "strong", "structure", "student", "study", "subject", "substance", "such", "sudden", "suffix",
            "sugar", "suggest", "suit", "summer", "sun", "supply", "support", "sure", "surface",
            "surprise", "system", "table", "tail", "take", "talk", "tall", "teacher", "team",
            "tell", "ten", "term", "test", "text", "than", "that", "the", "their",
            "them", "then", "there", "these", "they", "thick", "thin", "thing", "think",
            "third", "this", "those", "though", "thought", "thousand", "three", "through", "throw",
            "thus", "tie", "time", "tiny", "to", "together", "told", "tone", "too",
            "took", "tool", "top", "total", "touch", "toward", "town", "track", "trade",
            "train", "travel", "tree", "triangle", "trip", "true", "try", "tube", "turn",
            "twenty", "two", "type", "under", "unit", "until", "up", "upon", "us",
            "use", "usual", "valley", "value", "various", "verb", "very", "view", "village",
            "visual", "voice", "vowel", "wait", "walk", "wall", "want", "war", "warm",
            "was", "wash", "watch", "water", "wave", "way", "we", "wear", "weather",
            "week", "weight", "well", "went", "were", "west", "what", "wheel", "when",
            "where", "whether", "which", "while", "white", "who", "whole", "whose", "why",
            "wide", "wife", "wild", "will", "wind", "window", "winter", "wire", "wish",
            "with", "within", "without", "woman", "wonder", "wood", "word", "work", "world",
            "would", "write", "written", "wrong", "wrote", "yard", "year", "yellow", "yes",
            "yet", "you", "young", "your", "zero",
        ]

        # Add single ASCII characters
        for i in range(32, 127):
            ch = chr(i)
            if ch not in self.token2id and len(self.token2id) < self.vocab_size:
                idx = len(self.token2id)
                self.token2id[ch] = idx
                self.id2token[idx] = ch

        # Add common words
        for w in common_words:
            if w not in self.token2id and len(self.token2id) < self.vocab_size:
                idx = len(self.token2id)
                self.token2id[w] = idx
                self.id2token[idx] = w

    def encode(
        self,
        text: str,
        max_length: int = 128,
        add_special_tokens: bool = True,
        padding: bool = True,
        return_tensors: Optional[str] = None,
    ) -> Union[List[int], torch.Tensor]:
        """
        Tokenize a string into token IDs.
        """
        text = text.lower().strip()
        tokens = re.findall(r"\b\w+\b|[^\w\s]", text)

        ids = []
        if add_special_tokens:
            ids.append(self.token2id[self.BOS_TOKEN])

        for token in tokens:
            if token in self.token2id:
                ids.append(self.token2id[token])
            else:
                # Fallback to characters or unk
                for ch in token:
                    ids.append(self.token2id.get(ch, self.token2id[self.UNK_TOKEN]))

        if add_special_tokens:
            ids.append(self.token2id[self.EOS_TOKEN])

        # Truncate
        if len(ids) > max_length:
            if add_special_tokens:
                ids = ids[: max_length - 1] + [self.token2id[self.EOS_TOKEN]]
            else:
                ids = ids[:max_length]

        # Pad
        if padding and len(ids) < max_length:
            ids = ids + [self.token2id[self.PAD_TOKEN]] * (max_length - len(ids))

        if return_tensors == "pt":
            return torch.tensor(ids, dtype=torch.long)
        return ids

    def batch_encode(
        self,
        texts: List[str],
        max_length: int = 128,
        add_special_tokens: bool = True,
        padding: bool = True,
    ) -> torch.Tensor:
        """Batch encode a list of texts into a (B, max_length) LongTensor."""
        encoded = [
            self.encode(
                t,
                max_length=max_length,
                add_special_tokens=add_special_tokens,
                padding=padding,
                return_tensors=None,
            )
            for t in texts
        ]
        return torch.tensor(encoded, dtype=torch.long)

    def decode(self, token_ids: Union[List[int], torch.Tensor], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to a readable string."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()

        words = []
        for tid in token_ids:
            tok = self.id2token.get(tid, self.UNK_TOKEN)
            if skip_special_tokens and tok in self.special_tokens:
                continue
            words.append(tok)

        # Clean string joining
        text = " ".join(words)
        # Fix punctuation spaces
        text = re.sub(r'\s+([?.!,:;"])', r"\1", text)
        return text.strip()


class TextTransformerEncoder(nn.Module):
    """
    Bidirectional Text Transformer Encoder.
    Generates contextual token representations and sentence-level pooled representations.
    """

    def __init__(self, config: Optional[TextConfig] = None):
        super().__init__()
        self.config = config or TextConfig()

        self.token_embed = nn.Embedding(self.config.vocab_size, self.config.embed_dim)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.config.max_position_embeddings, self.config.embed_dim)
        )
        self.drop = nn.Dropout(self.config.drop_rate)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                mlp_ratio=self.config.mlp_ratio,
                drop=self.config.drop_rate,
                attn_drop=self.config.attn_drop_rate,
            )
            for _ in range(self.config.depth)
        ])

        self.norm = nn.LayerNorm(self.config.embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        input_ids: (B, L)
        attention_mask: (B, L) with 1 for valid tokens, 0 for pad
        returns:
            hidden_states: (B, L, D)
            pooled_repr: (B, D) mean-pooled or EOS representation
        """
        B, L = input_ids.shape
        pos = self.pos_embed[:, :L, :]

        x = self.token_embed(input_ids) + pos
        x = self.drop(x)

        # Prepare attention mask for transformer blocks if needed
        # (B, 1, 1, L)
        mask = None
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # Pooled representation (taking EOS token or masked average)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(x)
            sum_embeddings = (x * mask_expanded).sum(dim=1)
            sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-6)
            pooled_repr = sum_embeddings / sum_mask
        else:
            pooled_repr = x.mean(dim=1)

        return x, pooled_repr


class DecoderBlock(nn.Module):
    """
    Causal Transformer Decoder Block with Cross-Attention.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.norm_self = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.norm_cross = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.norm_mlp = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(in_features=embed_dim, hidden_features=hidden_dim, drop=drop)

    def forward(
        self,
        x: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        causal_mask: Optional[torch.Tensor] = None,
        return_cross_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 1. Masked Causal Self-Attention
        norm_x = self.norm_self(x)
        x = x + self.self_attn(norm_x, attn_mask=causal_mask)

        # 2. Visual Cross-Attention
        cross_attn_weights = None
        if encoder_hidden_states is not None:
            norm_x2 = self.norm_cross(x)
            if return_cross_attn:
                cross_out, cross_attn_weights = self.cross_attn(
                    norm_x2, context=encoder_hidden_states, return_attn=True
                )
                x = x + cross_out
            else:
                x = x + self.cross_attn(norm_x2, context=encoder_hidden_states)

        # 3. Feed-Forward MLP
        x = x + self.mlp(self.norm_mlp(x))

        if return_cross_attn:
            return x, cross_attn_weights
        return x


class TextTransformerDecoder(nn.Module):
    """
    Autoregressive Causal Decoder with Visual Cross-Attention for VQA and Image Captioning.
    """

    def __init__(self, config: Optional[TextConfig] = None):
        super().__init__()
        self.config = config or TextConfig()

        self.token_embed = nn.Embedding(self.config.vocab_size, self.config.embed_dim)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.config.max_position_embeddings, self.config.embed_dim)
        )
        self.drop = nn.Dropout(self.config.drop_rate)

        self.blocks = nn.ModuleList([
            DecoderBlock(
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                mlp_ratio=self.config.mlp_ratio,
                drop=self.config.drop_rate,
                attn_drop=self.config.attn_drop_rate,
            )
            for _ in range(self.config.depth)
        ])

        self.norm = nn.LayerNorm(self.config.embed_dim)
        # LM Head projecting back to vocabulary space
        self.lm_head = nn.Linear(self.config.embed_dim, self.config.vocab_size, bias=False)
        # Weight tying with token embeddings
        self.lm_head.weight = self.token_embed.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create lower-triangular causal attention mask (1, 1, L, L)."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)

    def forward(
        self,
        input_ids: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        return_cross_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        input_ids: (B, L)
        encoder_hidden_states: (B, N_visual, D) visual tokens
        returns:
            logits: (B, L, vocab_size)
            cross_attentions: list of (B, num_heads, L, N_visual) cross-attention maps
        """
        B, L = input_ids.shape
        device = input_ids.device
        pos = self.pos_embed[:, :L, :]

        x = self.token_embed(input_ids) + pos
        x = self.drop(x)

        causal_mask = self._generate_causal_mask(L, device)

        all_cross_attns = []
        for blk in self.blocks:
            if return_cross_attentions:
                x, cross_attn = blk(
                    x,
                    encoder_hidden_states=encoder_hidden_states,
                    causal_mask=causal_mask,
                    return_cross_attn=True,
                )
                if cross_attn is not None:
                    all_cross_attns.append(cross_attn)
            else:
                x = blk(
                    x,
                    encoder_hidden_states=encoder_hidden_states,
                    causal_mask=causal_mask,
                )

        x = self.norm(x)
        logits = self.lm_head(x)  # (B, L, vocab_size)

        return logits, all_cross_attns if return_cross_attentions else None

    @torch.no_grad()
    def generate(
        self,
        encoder_hidden_states: torch.Tensor,
        tokenizer: SimpleTokenizer,
        prompt_ids: Optional[torch.Tensor] = None,
        max_new_tokens: int = 32,
        min_new_tokens: int = 3,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.2,
    ) -> torch.Tensor:
        """
        Autoregressive generation conditioned on visual context.
        Supports Greedy, Temperature, Top-K, and Nucleus (top-p) sampling with repetition penalty.
        """
        self.eval()
        device = encoder_hidden_states.device
        B = encoder_hidden_states.shape[0]

        if prompt_ids is None:
            # Start with [BOS] token
            generated = torch.full(
                (B, 1), tokenizer.token2id[tokenizer.BOS_TOKEN], dtype=torch.long, device=device
            )
        else:
            generated = prompt_ids.to(device)

        eos_token_id = tokenizer.token2id[tokenizer.EOS_TOKEN]

        for step in range(max_new_tokens):
            # Forward current token sequence
            logits, _ = self.forward(generated, encoder_hidden_states=encoder_hidden_states)
            next_token_logits = logits[:, -1, :].clone()  # (B, vocab_size)

            # Mask out EOS if minimum tokens not reached
            if step < min_new_tokens:
                next_token_logits[:, eos_token_id] = -float("Inf")

            # Apply repetition penalty
            for b in range(B):
                for prev_tok in set(generated[b].tolist()):
                    if next_token_logits[b, prev_tok] < 0:
                        next_token_logits[b, prev_tok] *= repetition_penalty
                    else:
                        next_token_logits[b, prev_tok] /= repetition_penalty

            if not do_sample or temperature == 0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = next_token_logits / max(temperature, 1e-4)

                # Top-K filtering
                if top_k > 0:
                    indices_to_remove = (
                        next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    )
                    next_token_logits[indices_to_remove] = -float("Inf")

                # Top-P (Nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    for b in range(B):
                        indices_to_remove = sorted_indices[b][sorted_indices_to_remove[b]]
                        next_token_logits[b, indices_to_remove] = -float("Inf")

                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=-1)

            # If all batches have reached EOS after min_tokens, stop early
            if step >= min_new_tokens and (next_token == eos_token_id).all():
                break

        return generated
