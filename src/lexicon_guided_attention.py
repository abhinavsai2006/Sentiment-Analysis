"""
================================================================================
LEXICON-GUIDED TRANSFORMER ATTENTION (LGA)
================================================================================
NOVEL RESEARCH CONTRIBUTION — Publication-Grade Architecture

A hybrid architecture that injects lexicon-derived sentiment signals into
the transformer attention mechanism, enabling explainable, domain-adaptive
sentiment classification with interpretable attention patterns.

Mathematical Formulation:
────────────────────────────────────────────────────────────────────────────────
Standard Attention:
    α_std = softmax(QKᵀ / √d_k)

Lexicon-Guided Attention (LGA):
    L(t) = LexiconScore(token_t)  ∈ ℝ   (per-token lexicon score)

    Lexicon Bias Matrix:
    B_ij = λ · |L(token_j)|       (attend more to sentiment-bearing tokens)

    Guided Attention:
    α_guided = softmax(QKᵀ / √d_k + B)

    where λ is a learnable scalar initialised to 0.1

Confidence-Aware Fusion:
    Let κ = confidence of lexicon scorer ∈ [0, 1]
    Final attention:
    α_final = κ · α_guided + (1 - κ) · α_std

    When lexicon is confident (κ → 1): rely on guided attention
    When lexicon is uncertain (κ → 0): fall back to standard attention

Domain-Adaptive Weighting:
    λ_domain = σ(W_d · [CLS] + b_d)   (learned from [CLS] representation)
    Allows the model to learn domain-specific lexicon reliance.
────────────────────────────────────────────────────────────────────────────────

Architecture:
    1. Input Text → WordPiece Tokeniser
    2. Token IDs → DistilBERT Encoder (6 layers, 12 heads)
    3. Per-token Lexicon Score Extraction (parallel path)
    4. Lexicon Bias → injected into final attention layer
    5. [CLS] + Domain-Adaptive Gate → Classification Head
    6. Output: Predicted Class + Attention Explainability

Pseudocode:
────────────────────────────────────────────────────────────────────────────────
    ALGORITHM: Lexicon-Guided Transformer Attention (LGA)
    ─────────────────────────────────────────────────────

    INPUT:  Text T, Lexicon L, Pre-trained Transformer M
    OUTPUT: Class ŷ, Attention weights α, Explainability map E

    1.  tokens ← WordPieceTokenise(T)
    2.  H ← M.encode(tokens)                    // transformer hidden states
    3.  lex_scores ← [L.score(t) for t in tokens]  // parallel lexicon path
    4.  B ← λ · abs(lex_scores)                 // lexicon bias vector
    5.  Q, K, V ← H × W_Q, H × W_K, H × W_V   // attention projection
    6.  α_std ← softmax(QKᵀ / √d)              // standard attention
    7.  α_guided ← softmax(QKᵀ / √d + B)        // guided attention
    8.  κ ← lexicon_confidence(T)                // scalar ∈ [0, 1]
    9.  α_final ← κ · α_guided + (1-κ) · α_std  // confidence-aware fusion
    10. h_cls ← AttentionPooling(V, α_final)
    11. ŷ ← Classifier(h_cls)
    12. E ← α_final ⊙ lex_scores                // explainability map

    RETURN ŷ, α_final, E

References:
  - Vaswani et al. (2017) "Attention Is All You Need"
  - Sanh et al. (2019) "DistilBERT"
  - Ke et al. (2020) "SentiBERT: A Transferable Transformer-Based Architecture"
  - Tay et al. (2018) "Learning to Attend via Word-Aspect Associations"
================================================================================
"""

from __future__ import annotations
import math
import time
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger("sentiment_research.lga")
from gpu_utils import (
    append_gpu_log,
    clear_gpu_cache,
    get_gpu_info,
    get_torch_device,
    log_vram_snapshot,
    post_model_memory_cleanup,
    research_gpu_safe_profile,
)

# ── Optional imports ──
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    from transformers import AutoTokenizer, AutoModel, AutoConfig
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

try:
    from peft import get_peft_model, LoraConfig
    _HAS_PEFT = True
except Exception:
    _HAS_PEFT = False

try:
    import bitsandbytes as bnb
    _HAS_BNB = True
except Exception:
    _HAS_BNB = False


# ══════════════════════════════════════════════════════════════════════════════
#  LEXICON SCORE EXTRACTOR (Parallel Path)
# ══════════════════════════════════════════════════════════════════════════════

class LexiconScoreExtractor:
    """
    Extract per-token lexicon sentiment scores aligned to WordPiece tokens.

    Challenge: WordPiece splits words into subwords (e.g., "amazing" → "amaz", "##ing").
    Solution: Assign the full-word lexicon score to the FIRST subword token,
              and 0 to continuation tokens (##...).
    """

    def __init__(self, lexicon: Optional[Dict[str, float]] = None):
        if lexicon is None:
            from sentiment_lexicon import get_combined_lexicon
            lexicon = get_combined_lexicon(domains=["twitter", "movie", "finance"])
        self.lexicon = lexicon

    def extract_scores(
        self,
        tokens: List[str],
        tokenizer_output: Optional[Any] = None,
    ) -> List[float]:
        """
        Map lexicon scores to tokeniser output.

        Args:
            tokens: list of WordPiece tokens (e.g., ['[CLS]', 'amaz', '##ing', ...])

        Returns:
            list of float scores aligned to tokens
        """
        scores = []
        for tok in tokens:
            if tok.startswith("##") or tok in ("[CLS]", "[SEP]", "[PAD]"):
                scores.append(0.0)
            else:
                # Lookup in lexicon (lowercase)
                scores.append(self.lexicon.get(tok.lower(), 0.0))
        return scores

    def extract_batch_scores(
        self,
        batch_tokens: List[List[str]],
    ) -> List[List[float]]:
        """Extract scores for a batch of tokenised sequences."""
        return [self.extract_scores(tokens) for tokens in batch_tokens]


# ══════════════════════════════════════════════════════════════════════════════
#  LEXICON-GUIDED ATTENTION LAYER
# ══════════════════════════════════════════════════════════════════════════════

if _HAS_TORCH:

    def get_default_lora_config(
        task_type: str = "FEATURE_EXTRACTION",
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Return a safe default LoRA config for encoder fine-tuning."""
        if target_modules is None:
            target_modules = ["q_lin", "k_lin", "v_lin"]
        return {
            "task_type": task_type,
            "inference_mode": False,
            "r": r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
        }

    class LexiconGuidedAttention(nn.Module):
        """
        Lexicon-Guided Attention (LGA) Layer.

        Injects lexicon-derived sentiment bias into the attention computation:

            α_guided = softmax(QKᵀ / √d_k + λ · LexiconBias)

        where LexiconBias is derived from per-token lexicon scores.

        Args:
            hidden_dim: transformer hidden dimension (768 for BERT-base)
            num_heads: number of attention heads (12 for BERT-base)
            lambda_init: initial value for learnable bias scale (default 0.1)
        """

        def __init__(
            self,
            hidden_dim: int = 768,
            num_heads: int = 12,
            lambda_init: float = 0.1,
        ):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.num_heads = num_heads
            self.head_dim = hidden_dim // num_heads

            # Learnable scale for lexicon bias
            self.lambda_param = nn.Parameter(torch.tensor(lambda_init))

            # Projection to map lexicon scores to bias per head
            self.lex_proj = nn.Linear(1, num_heads, bias=False)

            # Domain-adaptive gate (learned from [CLS])
            self.domain_gate = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        def forward(
            self,
            query: torch.Tensor,      # (batch, seq_len, hidden_dim)
            key: torch.Tensor,         # (batch, seq_len, hidden_dim)
            value: torch.Tensor,       # (batch, seq_len, hidden_dim)
            lex_scores: torch.Tensor,  # (batch, seq_len) — per-token lexicon scores
            attention_mask: Optional[torch.Tensor] = None,
            cls_hidden: Optional[torch.Tensor] = None,  # (batch, hidden_dim)
        ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
            """
            Forward pass with lexicon-guided attention.

            Returns:
                context: (batch, seq_len, hidden_dim) — attended output
                attention_weights: (batch, num_heads, seq_len, seq_len) — for viz
                diagnostics: dict with lambda, gate values for explainability
            """
            batch_size, seq_len, _ = query.shape

            # ── Standard multi-head attention scores ──
            Q = query.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            K = key.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            V = value.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            # (batch, heads, seq, seq)
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # ── Lexicon bias ──
            # lex_scores: (batch, seq_len) → (batch, seq_len, 1)
            lex_input = lex_scores.unsqueeze(-1).float()

            # Project to per-head bias: (batch, seq_len, num_heads)
            lex_bias_per_head = self.lex_proj(lex_input)

            # Broadcast: bias applies to KEY dimension (columns of attention)
            # (batch, seq_len, num_heads) → (batch, num_heads, 1, seq_len)
            lex_bias = lex_bias_per_head.permute(0, 2, 1).unsqueeze(2)

            # Scale by learnable λ
            lex_bias_scaled = self.lambda_param * torch.abs(lex_bias)

            # ── Guided attention ──
            guided_scores = attn_scores + lex_bias_scaled

            # Apply attention mask (if provided)
            if attention_mask is not None:
                # attention_mask: (batch, seq_len) → (batch, 1, 1, seq_len)
                mask = attention_mask.unsqueeze(1).unsqueeze(2)
                guided_scores = guided_scores.masked_fill(mask == 0, -1e9)

            # ── Confidence-aware fusion ──
            alpha_std = F.softmax(attn_scores, dim=-1)
            alpha_guided = F.softmax(guided_scores, dim=-1)

            # Domain-adaptive gate κ ∈ [0, 1]
            if cls_hidden is not None:
                kappa = self.domain_gate(cls_hidden)  # (batch, 1)
                kappa = kappa.unsqueeze(1).unsqueeze(1)  # (batch, 1, 1, 1)
            else:
                kappa = torch.tensor(0.5, device=query.device)

            # Final attention: κ · guided + (1-κ) · standard
            alpha_final = kappa * alpha_guided + (1 - kappa) * alpha_std

            # ── Apply attention to values ──
            context = torch.matmul(alpha_final, V)
            context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)

            # Diagnostics for explainability
            diagnostics = {
                "lambda": self.lambda_param.detach(),
                "kappa": kappa.detach() if isinstance(kappa, torch.Tensor) else kappa,
                "alpha_std": alpha_std.detach(),
                "alpha_guided": alpha_guided.detach(),
                "alpha_final": alpha_final.detach(),
                "lex_bias": lex_bias_scaled.detach(),
            }

            return context, alpha_final, diagnostics


    # ══════════════════════════════════════════════════════════════════════════
    #  FULL LGA MODEL
    # ══════════════════════════════════════════════════════════════════════════

    class LexiconGuidedTransformer(nn.Module):
        """
        Full Lexicon-Guided Transformer (LGA) model for sentiment classification.

        Architecture:
            DistilBERT encoder → LGA layer on final hidden states → Classifier

        The LGA layer replaces the standard attention pooling with
        lexicon-guided attention, providing:
          1. Better sentiment focus (attend to sentiment-bearing tokens)
          2. Explainable attention (lexicon scores explain attention bias)
          3. Domain adaptivity (learned gate adjusts lexicon reliance)
        """

        def __init__(
            self,
            model_name: str = "distilbert-base-uncased",
            num_classes: int = 2,
            lambda_init: float = 0.1,
            dropout: float = 0.3,
            peft_config: Optional[Dict[str, Any]] = None,
        ):
            super().__init__()
            self.model_name = model_name

            # Load pre-trained transformer
            # Load config and encoder. Allow optional 8-bit loading via bitsandbytes
            config = AutoConfig.from_pretrained(model_name)
            load_kwargs = {"config": config}
            if peft_config and peft_config.get("load_in_8bit") and _HAS_BNB:
                load_kwargs.update({"load_in_8bit": True, "device_map": "auto"})
            self.encoder = AutoModel.from_pretrained(model_name, **load_kwargs)
            hidden_dim = config.hidden_size
            num_heads = config.num_attention_heads

            # LGA layer
            self.lga = LexiconGuidedAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                lambda_init=lambda_init,
            )

            # Classification head
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_classes),
            )

            # Projection for LGA query/key/value
            self.q_proj = nn.Linear(hidden_dim, hidden_dim)
            self.k_proj = nn.Linear(hidden_dim, hidden_dim)
            self.v_proj = nn.Linear(hidden_dim, hidden_dim)

            # Optionally apply PEFT/LoRA adapters to encoder
            if peft_config and _HAS_PEFT:
                try:
                    lora_cfg = LoraConfig(**peft_config.get("lora_kwargs", {}))
                    self.encoder = get_peft_model(self.encoder, lora_cfg)
                    logger.info("Applied PEFT/LoRA adapters to encoder")
                except Exception as e:
                    logger.warning(f"Failed to apply PEFT/LoRA: {e}")

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            lex_scores: torch.Tensor,
            return_attention: bool = False,
        ) -> Dict[str, torch.Tensor]:
            """
            Forward pass.

            Args:
                input_ids: (batch, seq_len) token IDs
                attention_mask: (batch, seq_len) padding mask
                lex_scores: (batch, seq_len) per-token lexicon scores
                return_attention: whether to return attention maps

            Returns:
                dict with logits, and optionally attention maps + diagnostics
            """
            # Encode with DistilBERT
            encoder_output = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            hidden_states = encoder_output.last_hidden_state  # (batch, seq, hidden)
            cls_hidden = hidden_states[:, 0, :]  # [CLS] token

            # Project for LGA
            Q = self.q_proj(hidden_states)
            K = self.k_proj(hidden_states)
            V = self.v_proj(hidden_states)

            # Apply Lexicon-Guided Attention
            context, attention_weights, diagnostics = self.lga(
                Q, K, V,
                lex_scores=lex_scores,
                attention_mask=attention_mask,
                cls_hidden=cls_hidden,
            )

            # Use [CLS] position from LGA output for classification
            cls_output = context[:, 0, :]
            logits = self.classifier(cls_output)

            output = {"logits": logits}
            if return_attention:
                output["attention"] = attention_weights
                output["diagnostics"] = diagnostics

            return output


    # ══════════════════════════════════════════════════════════════════════════
    #  TRAINING FUNCTION
    # ══════════════════════════════════════════════════════════════════════════

    def train_lga_model(
        X_train_texts: List[str],
        y_train: List,
        X_test_texts: List[str],
        y_test: List,
        lexicon: Optional[Dict[str, float]] = None,
        model_name: str = "distilbert-base-uncased",
        epochs: int = 5,
        batch_size: int = 16,
        lr: float = 2e-5,
        lambda_init: float = 0.1,
        max_len: int = 128,
        label_names: Optional[List[str]] = None,
        peft_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Train the Lexicon-Guided Transformer (LGA) model.

        Returns:
            metrics dict compatible with ModelComparison framework
        """
        if not _HAS_TORCH or not _HAS_TRANSFORMERS:
            return {
                "model_name": "LGA (Ours)",
                "error": "torch/transformers not installed",
                "f1_macro": 0.0,
            }

        from sklearn.metrics import (
            accuracy_score, f1_score, precision_recall_fscore_support,
            matthews_corrcoef, balanced_accuracy_score, confusion_matrix,
        )
        from sklearn.model_selection import train_test_split

        logger.info("Training Lexicon-Guided Transformer (LGA)...")

        # ── Setup ──
        device = get_torch_device(prefer_cuda=True) or torch.device("cpu")
        gpu_info = get_gpu_info()
        append_gpu_log("lga_start", {
            "device": str(device),
            "model_name": model_name,
            "train_samples": len(X_train_texts),
            "test_samples": len(X_test_texts),
        })
        lex_extractor = LexiconScoreExtractor(lexicon)

        max_len = min(int(max_len), 128)
        lga_safe = research_gpu_safe_profile()
        if lga_safe:
            batch_size = max(1, min(int(batch_size), 4))
        log_vram_snapshot("lga:before_train", {"max_len": max_len, "batch_size": batch_size})

        # Encode labels
        unique_labels = sorted(set(y_train) | set(y_test))
        label2id = {l: i for i, l in enumerate(unique_labels)}
        id2label = {i: l for l, i in label2id.items()}
        num_classes = len(unique_labels)

        # ── Validation split (10% of training; robust fallback for tiny datasets) ──
        encoded_y_train = [label2id[l] for l in y_train]
        min_val_size = max(len(unique_labels), int(math.ceil(0.1 * len(encoded_y_train))))
        val_size = min(max(min_val_size, 1), max(len(encoded_y_train) - 1, 1))
        try:
            tr_texts, val_texts, tr_labels, val_labels = train_test_split(
                list(X_train_texts), encoded_y_train,
                test_size=val_size, random_state=42,
                stratify=encoded_y_train,
            )
        except ValueError:
            tr_texts, val_texts, tr_labels, val_labels = train_test_split(
                list(X_train_texts), encoded_y_train,
                test_size=val_size, random_state=42,
                stratify=None,
            )

        # ── Tokenise ──
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        def encode_batch(texts, labels):
            """Tokenise and extract lexicon scores."""
            encodings = tokenizer(
                texts, truncation=True, padding=True,
                max_length=max_len, return_tensors="pt",
            )
            # Extract lexicon scores for each sample
            batch_lex = []
            for text in texts:
                tokens = tokenizer.tokenize(text)[:max_len - 2]
                tokens = ["[CLS]"] + tokens + ["[SEP]"]
                scores = lex_extractor.extract_scores(tokens)
                # Pad to max length
                pad_len = encodings["input_ids"].shape[1] - len(scores)
                scores = scores + [0.0] * pad_len
                batch_lex.append(scores[:encodings["input_ids"].shape[1]])

            lex_tensor = torch.tensor(batch_lex, dtype=torch.float)
            label_tensor = torch.tensor(labels, dtype=torch.long)
            return encodings, lex_tensor, label_tensor

        # ── Build model ──
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LexiconGuidedTransformer(
                model_name=model_name,
                num_classes=num_classes,
                lambda_init=lambda_init,
                peft_config=peft_config,
            ).to(device)

        # Optimizer should only update parameters that require gradients
        optim_params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = torch.optim.AdamW(optim_params, lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()

        # ── Training loop ──
        logger.info(f"  Device: {device}, Epochs: {epochs}, Batch: {batch_size}")
        t0 = time.time()
        best_val_f1 = 0.0
        patience_counter = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            n_batches = 0

            # Mini-batch training
            indices = list(range(len(tr_texts)))
            np.random.shuffle(indices)

            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start:start + batch_size]
                batch_texts = [tr_texts[i] for i in batch_idx]
                batch_labels = [tr_labels[i] for i in batch_idx]

                encodings, lex_tensor, label_tensor = encode_batch(batch_texts, batch_labels)

                input_ids = encodings["input_ids"].to(device)
                attn_mask = encodings["attention_mask"].to(device)
                lex_scores = lex_tensor.to(device)
                labels = label_tensor.to(device)

                optimizer.zero_grad()
                output = model(input_ids, attn_mask, lex_scores)
                loss = criterion(output["logits"], labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)

            # ── Validation ──
            model.eval()
            val_preds = []
            with torch.no_grad():
                for start in range(0, len(val_texts), batch_size * 2):
                    batch_texts = val_texts[start:start + batch_size * 2]
                    batch_labels = val_labels[start:start + batch_size * 2]
                    encodings, lex_tensor, label_tensor = encode_batch(batch_texts, batch_labels)
                    output = model(
                        encodings["input_ids"].to(device),
                        encodings["attention_mask"].to(device),
                        lex_tensor.to(device),
                    )
                    preds = output["logits"].argmax(dim=1).cpu().tolist()
                    val_preds.extend(preds)

            val_f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)
            logger.info(f"  Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}, val_f1={val_f1:.4f}")

            # Early stopping
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= 3:
                    logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

        train_time = time.time() - t0

        # ── Load best model & evaluate on test ──
        model.load_state_dict(best_state)
        model.eval()

        test_labels_enc = [label2id[l] for l in y_test]
        test_preds = []
        t0 = time.time()

        with torch.no_grad():
            for start in range(0, len(X_test_texts), batch_size * 2):
                batch_texts = list(X_test_texts)[start:start + batch_size * 2]
                batch_labels = test_labels_enc[start:start + batch_size * 2]
                encodings, lex_tensor, label_tensor = encode_batch(batch_texts, batch_labels)
                output = model(
                    encodings["input_ids"].to(device),
                    encodings["attention_mask"].to(device),
                    lex_tensor.to(device),
                )
                preds = output["logits"].argmax(dim=1).cpu().tolist()
                test_preds.extend(preds)

        infer_time = time.time() - t0

        # Convert predictions back to original labels
        y_pred = [id2label[p] for p in test_preds]
        y_test_orig = list(y_test)

        # ── Compute metrics ──
        acc = accuracy_score(y_test_orig, y_pred)
        p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_test_orig, y_pred, average="macro", zero_division=0)
        p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_test_orig, y_pred, average="weighted", zero_division=0)
        mcc = matthews_corrcoef(y_test_orig, y_pred)
        bal = balanced_accuracy_score(y_test_orig, y_pred)
        cm = confusion_matrix(y_test_orig, y_pred, labels=unique_labels)

        # Get final λ value
        final_lambda = model.lga.lambda_param.item()

        metrics = {
            "model_name": "LGA-DistilBERT (Ours)",
            "accuracy": round(acc, 4),
            "precision_macro": round(p_m, 4),
            "recall_macro": round(r_m, 4),
            "f1_macro": round(f1_m, 4),
            "precision_weighted": round(p_w, 4),
            "recall_weighted": round(r_w, 4),
            "f1_weighted": round(f1_w, 4),
            "mcc": round(mcc, 4),
            "balanced_accuracy": round(bal, 4),
            "confusion_matrix": cm.tolist(),
            "labels": unique_labels,
            "train_time_sec": round(train_time, 2),
            "infer_time_sec": round(infer_time, 4),
            "samples_per_sec": round(len(y_test) / max(infer_time, 1e-3), 0),
            "learned_lambda": round(final_lambda, 4),
            "device": str(device),
            "gpu_info": gpu_info.__dict__,
            "model_obj": model,
        }

        logger.info(
            f"LGA: Acc={acc:.4f} F1={f1_m:.4f} MCC={mcc:.4f} λ={final_lambda:.4f}"
        )
        if lga_safe:
            metrics.pop("model_obj", None)
            try:
                model.cpu()
                del model
            except Exception:
                pass
        post_model_memory_cleanup(aggressive=True)
        log_vram_snapshot("lga:after_release")
        return metrics


    def train_lga_model_with_peft(
        X_train_texts: List[str],
        y_train: List,
        X_test_texts: List[str],
        y_test: List,
        lexicon: Optional[Dict[str, float]] = None,
        model_name: str = "distilbert-base-uncased",
        epochs: int = 5,
        batch_size: int = 16,
        lr: float = 2e-5,
        lambda_init: float = 0.1,
        max_len: int = 128,
        lora_overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Train LGA with PEFT/LoRA adapters when available."""
        lora_kwargs = get_default_lora_config()
        if lora_overrides:
            lora_kwargs.update(lora_overrides)
        peft_cfg = {"lora_kwargs": lora_kwargs, "load_in_8bit": False}

        result = train_lga_model(
            X_train_texts=X_train_texts,
            y_train=y_train,
            X_test_texts=X_test_texts,
            y_test=y_test,
            lexicon=lexicon,
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            lambda_init=lambda_init,
            max_len=max_len,
            peft_config=peft_cfg,
        )
        result["peft_enabled"] = bool(_HAS_PEFT)
        result["peft_config"] = peft_cfg
        return result

else:
    # Stubs when PyTorch is not available
    class LexiconGuidedAttention:
        pass

    class LexiconGuidedTransformer:
        pass

    def train_lga_model(*args, **kwargs):
        return {"model_name": "LGA (Ours)", "error": "torch not installed", "f1_macro": 0.0}

    def get_default_lora_config(*args, **kwargs):
        return {}

    def train_lga_model_with_peft(*args, **kwargs):
        return {"model_name": "LGA-PEFT (Ours)", "error": "torch/peft not installed", "f1_macro": 0.0}
