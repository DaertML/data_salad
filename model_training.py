"""
Model Training Script for Data Mix Optimization
Trains models on different dataset mixtures and compares performance
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from transformers import (
    GPT2Config, GPT2LMHeadModel, GPT2Tokenizer,
    Trainer, TrainingArguments, TrainerCallback
)
from datasets import load_dataset
import numpy as np
from typing import List, Dict, Tuple
import json
from dataclasses import dataclass, asdict
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings('ignore')


@dataclass
class TrainingMetrics:
    """Container for training run metrics"""
    mixture_id: str
    dataset_weights: Dict[str, float]
    
    # Training metrics
    final_train_loss: float
    final_eval_loss: float
    best_eval_loss: float
    loss_convergence_speed: float  # Epochs to reach 90% of best loss
    
    # Stability metrics
    loss_variance: float  # Variance across training
    gradient_norm_mean: float
    gradient_norm_variance: float
    num_loss_spikes: int  # Times loss increased significantly
    
    # Performance metrics
    eval_perplexity: float
    
    # Efficiency metrics
    training_time: float
    samples_per_second: float
    
    # Overall score
    performance_score: float
    stability_score: float
    overall_score: float


class MixedDataset(Dataset):
    """Custom dataset that mixes multiple datasets"""
    
    def __init__(self, dataset_names: List[str], weights: List[float], 
                 tokenizer, max_samples: int = 10000, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        self.dataset_labels = []
        
        print(f"\nLoading mixed dataset...")
        for ds_name, weight in zip(dataset_names, weights):
            n_samples = int(max_samples * weight)
            print(f"  {ds_name}: {n_samples} samples ({weight*100:.1f}%)")
            
            try:
                ds = load_dataset(ds_name, split='train', streaming=True)
                
                count = 0
                for example in ds:
                    if count >= n_samples:
                        break
                    
                    text = self._extract_text(example)
                    if text and len(text.strip()) > 20:
                        self.samples.append(text)
                        self.dataset_labels.append(ds_name)
                        count += 1
                
            except Exception as e:
                print(f"  Warning: Could not load {ds_name}: {e}")
        
        print(f"Total samples loaded: {len(self.samples)}")
    
    def _extract_text(self, example: dict) -> str:
        """Extract text from example"""
        text_fields = ['text', 'content', 'article', 'body', 'prompt', 'completion']
        
        for field in text_fields:
            if field in example and example[field]:
                return str(example[field])
        
        if 'messages' in example:
            return ' '.join([m.get('content', '') for m in example['messages']])
        
        return ' '.join([str(v) for v in example.values() if isinstance(v, str)])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        text = self.samples[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze()
        }


class MetricsCallback(TrainerCallback):
    """Custom callback to track detailed metrics during training"""
    
    def __init__(self):
        self.train_losses = []
        self.eval_losses = []
        self.gradient_norms = []
        self.learning_rates = []
        self.loss_spikes = 0
        self.last_loss = None
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Track metrics during training"""
        if logs:
            if 'loss' in logs:
                current_loss = logs['loss']
                self.train_losses.append(current_loss)
                
                # Detect loss spikes
                if self.last_loss is not None:
                    if current_loss > self.last_loss * 1.5:  # 50% increase
                        self.loss_spikes += 1
                
                self.last_loss = current_loss
            
            if 'eval_loss' in logs:
                self.eval_losses.append(logs['eval_loss'])
            
            if 'learning_rate' in logs:
                self.learning_rates.append(logs['learning_rate'])
    
    def on_step_end(self, args, state, control, **kwargs):
        """Track gradient norms"""
        if 'model' in kwargs:
            model = kwargs['model']
            total_norm = 0.0
            
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            
            total_norm = total_norm ** 0.5
            self.gradient_norms.append(total_norm)


class DataMixTrainer:
    """Trains models on different data mixtures and compares performance"""
    
    def __init__(self, model_name: str = 'gpt2', output_dir: str = './mix_experiments'):
        self.model_name = model_name
        self.output_dir = output_dir
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.results = []
    
    def create_model(self, vocab_size: int = None):
        """Create a fresh model instance"""
        if vocab_size is None:
            vocab_size = len(self.tokenizer)
        
        config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=512,
            n_embd=256,  # Smaller for faster training
            n_layer=4,   # Fewer layers
            n_head=4,
        )
        
        model = GPT2LMHeadModel(config)
        return model
    
    def train_on_mixture(self, 
                        dataset_names: List[str], 
                        weights: List[float],
                        mixture_id: str,
                        num_train_samples: int = 5000,
                        num_eval_samples: int = 500,
                        num_epochs: int = 3,
                        batch_size: int = 8) -> TrainingMetrics:
        """
        Train a model on a specific data mixture
        """
        print(f"\n{'='*70}")
        print(f"Training Mixture: {mixture_id}")
        print(f"{'='*70}")
        print(f"Datasets: {dataset_names}")
        print(f"Weights: {[f'{w:.3f}' for w in weights]}")
        
        # Create datasets
        train_dataset = MixedDataset(
            dataset_names, weights, self.tokenizer, 
            max_samples=num_train_samples
        )
        
        eval_dataset = MixedDataset(
            dataset_names, weights, self.tokenizer,
            max_samples=num_eval_samples
        )
        
        # Create model
        model = self.create_model()
        
        # Setup training
        training_args = TrainingArguments(
            output_dir=f"{self.output_dir}/{mixture_id}",
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=f"{self.output_dir}/{mixture_id}/logs",
            logging_steps=50,
            eval_steps=100,
            save_steps=500,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            report_to="none",
            fp16=torch.cuda.is_available(),
        )
        
        # Metrics callback
        metrics_callback = MetricsCallback()
        
        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=[metrics_callback]
        )
        
        # Train
        import time
        start_time = time.time()
        
        print("\nStarting training...")
        train_result = trainer.train()
        
        training_time = time.time() - start_time
        
        # Evaluate
        print("\nEvaluating...")
        eval_results = trainer.evaluate()
        
        # Calculate metrics
        train_losses = metrics_callback.train_losses
        eval_losses = metrics_callback.eval_losses
        gradient_norms = metrics_callback.gradient_norms
        
        # Loss convergence speed (epochs to reach 90% of best loss)
        if eval_losses:
            best_loss = min(eval_losses)
            target_loss = best_loss / 0.9
            convergence_idx = next((i for i, loss in enumerate(eval_losses) 
                                  if loss <= target_loss), len(eval_losses))
            convergence_speed = convergence_idx / max(len(eval_losses), 1)
        else:
            convergence_speed = 1.0
        
        # Calculate metrics
        metrics = TrainingMetrics(
            mixture_id=mixture_id,
            dataset_weights={ds: w for ds, w in zip(dataset_names, weights)},
            final_train_loss=train_losses[-1] if train_losses else 0.0,
            final_eval_loss=eval_results.get('eval_loss', 0.0),
            best_eval_loss=min(eval_losses) if eval_losses else 0.0,
            loss_convergence_speed=convergence_speed,
            loss_variance=np.var(train_losses) if train_losses else 0.0,
            gradient_norm_mean=np.mean(gradient_norms) if gradient_norms else 0.0,
            gradient_norm_variance=np.var(gradient_norms) if gradient_norms else 0.0,
            num_loss_spikes=metrics_callback.loss_spikes,
            eval_perplexity=np.exp(eval_results.get('eval_loss', 0.0)),
            training_time=training_time,
            samples_per_second=len(train_dataset) * num_epochs / training_time,
            performance_score=0.0,  # Calculate below
            stability_score=0.0,
            overall_score=0.0
        )
        
        # Calculate composite scores
        # Performance: lower perplexity and faster convergence is better
        perf_score = (
            (1.0 / (1.0 + metrics.eval_perplexity / 100)) * 0.6 +
            (1.0 - metrics.loss_convergence_speed) * 0.4
        )
        
        # Stability: lower variance and fewer spikes is better
        stability_score = (
            (1.0 / (1.0 + metrics.loss_variance * 10)) * 0.4 +
            (1.0 / (1.0 + metrics.gradient_norm_variance)) * 0.3 +
            (1.0 / (1.0 + metrics.num_loss_spikes)) * 0.3
        )
        
        # Overall score
        overall_score = perf_score * 0.6 + stability_score * 0.4
        
        metrics.performance_score = perf_score
        metrics.stability_score = stability_score
        metrics.overall_score = overall_score
        
        print(f"\n{'='*70}")
        print(f"Training Complete - {mixture_id}")
        print(f"{'='*70}")
        print(f"Final Eval Loss:      {metrics.final_eval_loss:.4f}")
        print(f"Eval Perplexity:      {metrics.eval_perplexity:.2f}")
        print(f"Loss Spikes:          {metrics.num_loss_spikes}")
        print(f"Performance Score:    {metrics.performance_score:.4f}")
        print(f"Stability Score:      {metrics.stability_score:.4f}")
        print(f"Overall Score:        {metrics.overall_score:.4f} ⭐")
        print(f"{'='*70}")
        
        self.results.append(metrics)
        return metrics
    
    def compare_mixtures(self, 
                        dataset_names: List[str],
                        mixture_configs: List[Tuple[str, List[float]]],
                        **training_kwargs) -> List[TrainingMetrics]:
        """
        Train and compare multiple mixture configurations
        
        Args:
            dataset_names: List of dataset names
            mixture_configs: List of (mixture_id, weights) tuples
            **training_kwargs: Additional arguments for train_on_mixture
        """
        print(f"\n{'='*70}")
        print(f"COMPARING {len(mixture_configs)} DATA MIXTURES")
        print(f"{'='*70}")
        
        all_metrics = []
        
        for mixture_id, weights in mixture_configs:
            metrics = self.train_on_mixture(
                dataset_names=dataset_names,
                weights=weights,
                mixture_id=mixture_id,
                **training_kwargs
            )
            all_metrics.append(metrics)
        
        # Sort by overall score
        all_metrics.sort(key=lambda m: m.overall_score, reverse=True)
        
        # Print comparison
        print(f"\n{'='*70}")
        print("FINAL COMPARISON - RANKED BY OVERALL SCORE")
        print(f"{'='*70}")
        
        for i, m in enumerate(all_metrics, 1):
            print(f"\n#{i} - {m.mixture_id}")
            print(f"  Overall Score:    {m.overall_score:.4f} ⭐")
            print(f"  Performance:      {m.performance_score:.4f}")
            print(f"  Stability:        {m.stability_score:.4f}")
            print(f"  Perplexity:       {m.eval_perplexity:.2f}")
            print(f"  Loss Spikes:      {m.num_loss_spikes}")
            print(f"  Weights:          {[f'{w:.2f}' for w in m.dataset_weights.values()]}")
        
        print(f"\n{'='*70}")
        print(f"🏆 WINNER: {all_metrics[0].mixture_id}")
        print(f"{'='*70}")
        
        return all_metrics
    
    def grid_search_mixtures(self,
                           dataset_names: List[str],
                           n_points: int = 5,
                           **training_kwargs) -> List[TrainingMetrics]:
        """
        Grid search over mixture space
        """
        print(f"\nGenerating {n_points}^{len(dataset_names)-1} mixture configurations...")
        
        mixture_configs = []
        
        if len(dataset_names) == 2:
            for i in range(n_points):
                w1 = i / (n_points - 1)
                w2 = 1.0 - w1
                mixture_id = f"mix_{w1:.2f}_{w2:.2f}"
                mixture_configs.append((mixture_id, [w1, w2]))
        
        elif len(dataset_names) == 3:
            for i in range(n_points):
                w1 = i / (n_points - 1)
                for j in range(n_points - i):
                    w2 = j / (n_points - 1)
                    w3 = 1.0 - w1 - w2
                    if w3 >= 0:
                        mixture_id = f"mix_{w1:.2f}_{w2:.2f}_{w3:.2f}"
                        mixture_configs.append((mixture_id, [w1, w2, w3]))
        
        else:
            print("Warning: Grid search only supports 2-3 datasets. Using random sampling.")
            for i in range(n_points ** 2):
                weights = np.random.dirichlet(np.ones(len(dataset_names)))
                mixture_id = f"mix_random_{i}"
                mixture_configs.append((mixture_id, weights.tolist()))
        
        return self.compare_mixtures(dataset_names, mixture_configs, **training_kwargs)
    
    def save_results(self, filename: str = 'training_comparison.json'):
        """Save all results to file"""
        results_dict = {
            'results': [asdict(m) for m in self.results],
            'best_mixture': asdict(max(self.results, key=lambda m: m.overall_score))
        }
        
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"\n✓ Results saved to {filepath}")
    
    def plot_comparison(self, save_path: str = None):
        """Create visualization of results"""
        if not self.results:
            print("No results to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        mixture_ids = [m.mixture_id for m in self.results]
        
        # Plot 1: Overall scores
        ax = axes[0, 0]
        overall_scores = [m.overall_score for m in self.results]
        perf_scores = [m.performance_score for m in self.results]
        stab_scores = [m.stability_score for m in self.results]
        
        x = np.arange(len(mixture_ids))
        width = 0.25
        
        ax.bar(x - width, overall_scores, width, label='Overall', alpha=0.8)
        ax.bar(x, perf_scores, width, label='Performance', alpha=0.8)
        ax.bar(x + width, stab_scores, width, label='Stability', alpha=0.8)
        
        ax.set_xlabel('Mixture')
        ax.set_ylabel('Score')
        ax.set_title('Mixture Comparison: Scores')
        ax.set_xticks(x)
        ax.set_xticklabels(mixture_ids, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Perplexity
        ax = axes[0, 1]
        perplexities = [m.eval_perplexity for m in self.results]
        ax.bar(mixture_ids, perplexities, alpha=0.8, color='coral')
        ax.set_xlabel('Mixture')
        ax.set_ylabel('Perplexity')
        ax.set_title('Eval Perplexity (Lower is Better)')
        ax.set_xticklabels(mixture_ids, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Loss spikes
        ax = axes[1, 0]
        spikes = [m.num_loss_spikes for m in self.results]
        ax.bar(mixture_ids, spikes, alpha=0.8, color='red')
        ax.set_xlabel('Mixture')
        ax.set_ylabel('Number of Spikes')
        ax.set_title('Training Instability: Loss Spikes')
        ax.set_xticklabels(mixture_ids, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Training efficiency
        ax = axes[1, 1]
        efficiency = [m.samples_per_second for m in self.results]
        ax.bar(mixture_ids, efficiency, alpha=0.8, color='green')
        ax.set_xlabel('Mixture')
        ax.set_ylabel('Samples/Second')
        ax.set_title('Training Efficiency')
        ax.set_xticklabels(mixture_ids, rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(os.path.join(self.output_dir, save_path), dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        else:
            plt.savefig(os.path.join(self.output_dir, 'mixture_comparison.png'), 
                       dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to mixture_comparison.png")
        
        plt.close()


# Example usage
if __name__ == "__main__":
    # Initialize trainer
    trainer = DataMixTrainer(output_dir='./data_mix_experiments')
    
    # Define datasets to mix
    datasets = ['wikitext', 'openwebtext']
    
    # Option 1: Compare specific mixtures
    print("\n" + "="*70)
    print("OPTION 1: COMPARING PREDEFINED MIXTURES")
    print("="*70)
    
    mixtures = [
        ("uniform", [0.5, 0.5]),
        ("wiki_heavy", [0.8, 0.2]),
        ("web_heavy", [0.2, 0.8]),
    ]
    
    results = trainer.compare_mixtures(
        dataset_names=datasets,
        mixture_configs=mixtures,
        num_train_samples=2000,  # Smaller for demo
        num_eval_samples=200,
        num_epochs=2,
        batch_size=4
    )
    
    # Option 2: Grid search (uncomment to use)
    # print("\n" + "="*70)
    # print("OPTION 2: GRID SEARCH")
    # print("="*70)
    # 
    # results = trainer.grid_search_mixtures(
    #     dataset_names=datasets,
    #     n_points=3,
    #     num_train_samples=2000,
    #     num_eval_samples=200,
    #     num_epochs=2,
    #     batch_size=4
    # )
    
    # Save and visualize
    trainer.save_results()
    trainer.plot_comparison()
    
    print("\n" + "="*70)
    print("✓ EXPERIMENT COMPLETE")
    print("="*70)
