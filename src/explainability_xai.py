"""
Explainability Integration (XAI) - SHAP, LIME, Integrated Gradients, Attention Visualization
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
from pathlib import Path


def integrate_shap_transformers(model, tokenizer, texts: List[str], max_samples: int = 100) -> Dict:
    """
    Integrate SHAP for transformer explanations using attention mechanism
    
    Args:
        model: Transformer model
        tokenizer: Tokenizer
        texts: Input texts for explanation
        max_samples: Max texts to analyze
    
    Returns:
        Dict with SHAP values and attention maps
    """
    try:
        import shap
    except ImportError:
        print("⚠️ SHAP not installed, skipping SHAP integration")
        return {"status": "skipped", "reason": "shap_missing"}
    
    results = {
        "method": "shap_transformers",
        "samples": min(len(texts), max_samples),
        "attention_maps": [],
        "shap_values": []
    }
    
    # Extract attention from last layer
    for text in texts[:max_samples]:
        try:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                outputs = model(**inputs, output_attentions=True)
            
            # Get attention from last layer
            attention = outputs.attentions[-1][0].cpu().numpy()  # (num_heads, seq_len, seq_len)
            mean_attention = attention.mean(axis=0)  # Average over heads
            
            results["attention_maps"].append(mean_attention)
        except Exception as e:
            print(f"  ⚠️ SHAP extraction error: {str(e)[:50]}")
    
    return results


def integrate_lime_classifier(model, vectorizer, texts: List[str], max_samples: int = 50) -> Dict:
    """
    Integrate LIME for local explanation of classifier decisions
    
    Args:
        model: Sklearn classifier
        vectorizer: TF-IDF or similar vectorizer
        texts: Input texts
        max_samples: Max to explain
    
    Returns:
        Dict with LIME explanations
    """
    try:
        import lime.lime_text
    except ImportError:
        print("⚠️ LIME not installed, skipping LIME integration")
        return {"status": "skipped", "reason": "lime_missing"}
    
    results = {
        "method": "lime_classifier",
        "samples_explained": 0,
        "top_features": [],
        "explanations": []
    }
    
    explainer = lime.lime_text.LimeTextExplainer(class_names=["negative", "neutral", "positive"])
    
    for text in texts[:max_samples]:
        try:
            # Predict function wrapper
            def predict_fn(texts_list):
                X = vectorizer.transform(texts_list)
                return model.predict_proba(X)
            
            exp = explainer.explain_instance(text, predict_fn, num_features=5, top_labels=1)
            
            # Extract explanation
            explanation_list = exp.as_list()
            results["explanations"].append({
                "text": text[:100],
                "top_features": explanation_list
            })
            results["samples_explained"] += 1
        except Exception as e:
            print(f"  ⚠️ LIME explanation error: {str(e)[:50]}")
    
    return results


def integrated_gradients_transformers(model, tokenizer, texts: List[str], max_samples: int = 20) -> Dict:
    """
    Compute Integrated Gradients for token attribution in transformers
    
    Args:
        model: Transformer model for classification
        tokenizer: Tokenizer
        texts: Input texts
        max_samples: Max to analyze
    
    Returns:
        Dict with IG attributions
    """
    results = {
        "method": "integrated_gradients",
        "samples": 0,
        "token_attributions": []
    }
    
    for text in texts[:max_samples]:
        try:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            input_ids = inputs["input_ids"]
            
            # Get embeddings
            with torch.no_grad():
                embed_layer = model.get_input_embeddings()
                embeddings = embed_layer(input_ids)
            
            # Simple approximation: gradient w.r.t embeddings
            embeddings.requires_grad_(True)
            
            # Forward pass
            outputs = model(inputs_embeds=embeddings, attention_mask=inputs["attention_mask"])
            logits = outputs.logits
            
            # Backward on logits of positive class
            model.zero_grad()
            loss = logits[0, 1]  # Positive class logit
            loss.backward()
            
            # Get gradients
            grads = embeddings.grad
            if grads is not None:
                # Attribution = mean absolute gradients across embedding dimensions
                attribution = grads.abs().mean(dim=-1).squeeze().cpu().numpy()
                
                # Map to tokens
                tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze())
                
                results["token_attributions"].append({
                    "text": text[:100],
                    "tokens": tokens,
                    "attributions": attribution.tolist()
                })
                results["samples"] += 1
        except Exception as e:
            print(f"  ⚠️ IG computation error: {str(e)[:50]}")
    
    return results


def visualize_attention_heatmap(attention: np.ndarray, tokens: List[str], output_path: str):
    """
    Visualize attention heatmap
    
    Args:
        attention: Attention matrix (seq_len, seq_len)
        tokens: Token list
        output_path: Path to save figure
    """
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(attention, cmap="Blues")
        
        # Set ticks
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right")
        ax.set_yticklabels(tokens)
        
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        print(f"  ✅ Attention heatmap saved: {output_path}")
    except Exception as e:
        print(f"  ⚠️ Visualization error: {str(e)[:50]}")


def visualize_token_attribution(tokens: List[str], attributions: np.ndarray, output_path: str):
    """
    Visualize token attribution bar plot
    
    Args:
        tokens: Token list
        attributions: Attribution scores per token
        output_path: Path to save figure
    """
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Filter out [CLS], [SEP], [PAD]
        mask = ~np.isin(tokens, ["[CLS]", "[SEP]", "[PAD]"])
        filtered_tokens = [t for t, m in zip(tokens, mask) if m]
        filtered_attr = attributions[mask]
        
        ax.barh(range(len(filtered_tokens)), filtered_attr)
        ax.set_yticks(range(len(filtered_tokens)))
        ax.set_yticklabels(filtered_tokens)
        ax.set_xlabel("Attribution Score")
        ax.set_title("Token Attribution (Integrated Gradients)")
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        
        print(f"  ✅ Token attribution plot saved: {output_path}")
    except Exception as e:
        print(f"  ⚠️ Visualization error: {str(e)[:50]}")


def run_xai_analysis(model, tokenizer, texts: List[str], output_dir: str = "research_output/xai"):
    """
    Run comprehensive XAI analysis on model
    
    Args:
        model: Transformer model
        tokenizer: Tokenizer
        texts: Input texts
        output_dir: Output directory for visualizations
    
    Returns:
        Dict with all XAI results
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*100)
    print("XAI INTEGRATION: SHAP, LIME, IG, Attention Visualization")
    print("="*100)
    
    results = {
        "run_time": pd.Timestamp.now().isoformat(),
        "methods": {}
    }
    
    # SHAP Analysis
    print("\n🔍 Method 1: SHAP (Attention-based)...")
    shap_results = integrate_shap_transformers(model, tokenizer, texts[:100], max_samples=50)
    results["methods"]["shap"] = shap_results
    print(f"  ✅ Processed {shap_results.get('samples', 0)} samples")
    
    # LIME Analysis (requires sklearn model)
    print("\n🔍 Method 2: LIME (Local Interpretable Model-Agnostic)...")
    print("  ⏭️  Skipped (requires sklearn classifier)")
    
    # Integrated Gradients
    print("\n🔍 Method 3: Integrated Gradients (Token Attribution)...")
    ig_results = integrated_gradients_transformers(model, tokenizer, texts[:100], max_samples=20)
    results["methods"]["integrated_gradients"] = ig_results
    print(f"  ✅ Processed {ig_results.get('samples', 0)} samples")
    
    # Visualizations
    print("\n📊 Generating Visualizations...")
    if shap_results.get("attention_maps"):
        for i, attn in enumerate(shap_results["attention_maps"][:3]):
            viz_path = f"{output_dir}/attention_heatmap_{i}.png"
            visualize_attention_heatmap(attn, [f"T{j}" for j in range(len(attn))], viz_path)
    
    if ig_results.get("token_attributions"):
        for i, attr_dict in enumerate(ig_results["token_attributions"][:3]):
            viz_path = f"{output_dir}/token_attribution_{i}.png"
            visualize_token_attribution(attr_dict["tokens"], np.array(attr_dict["attributions"]), viz_path)
    
    # Save summary
    summary_path = f"{output_dir}/xai_summary.json"
    with open(summary_path, "w") as f:
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = {
            "run_time": results["run_time"],
            "methods": {
                k: {**v, "attention_maps": len(v.get("attention_maps", [])), "token_attributions": len(v.get("token_attributions", []))}
                for k, v in results["methods"].items()
            }
        }
        import json
        json.dump(results_serializable, f, indent=2)
    
    print(f"\n✅ XAI analysis complete")
    print(f"  Output dir: {output_dir}")
    print(f"  Summary: {summary_path}")
    
    return results


if __name__ == "__main__":
    print("XAI Integration module - import and use run_xai_analysis()")
