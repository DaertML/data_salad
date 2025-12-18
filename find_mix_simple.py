"""
LLM Dataset Quality Analyzer
Analyzes datasets for signal-to-noise ratio, completeness, and repetitiveness
Finds optimal mixtures to minimize training spikes
"""

import numpy as np
from datasets import load_dataset
from collections import Counter, defaultdict
import re
from typing import List, Dict, Tuple
import hashlib
from dataclasses import dataclass
import json

@dataclass
class DatasetMetrics:
    """Container for dataset quality metrics"""
    name: str
    signal_to_noise: float
    completeness_score: float
    repetition_score: float
    vocabulary_diversity: float
    length_variance: float
    quality_score: float
    sample_count: int

class DatasetQualityAnalyzer:
    """Analyzes dataset quality for LLM training"""
    
    def __init__(self, max_samples: int = 10000):
        self.max_samples = max_samples
        self.metrics_cache = {}
        
    def load_dataset_samples(self, dataset_name: str, split: str = 'train') -> List[str]:
        """Load samples from HuggingFace dataset"""
        try:
            ds = load_dataset(dataset_name, split=split, streaming=True)
            samples = []
            
            for i, example in enumerate(ds):
                if i >= self.max_samples:
                    break
                
                # Extract text from common field names
                text = self._extract_text(example)
                if text:
                    samples.append(text)
            
            print(f"Loaded {len(samples)} samples from {dataset_name}")
            return samples
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
            return []
    
    def _extract_text(self, example: dict) -> str:
        """Extract text from dataset example"""
        text_fields = ['text', 'content', 'article', 'body', 'prompt', 'completion', 'input', 'output']
        
        for field in text_fields:
            if field in example and example[field]:
                return str(example[field])
        
        # If conversation format
        if 'messages' in example:
            return ' '.join([m.get('content', '') for m in example['messages']])
        
        # Fallback: concatenate all string values
        return ' '.join([str(v) for v in example.values() if isinstance(v, str)])
    
    def calculate_signal_to_noise(self, samples: List[str]) -> float:
        """
        Calculate signal-to-noise ratio
        High signal = meaningful content, proper structure
        Low noise = minimal garbage, malformed text, or repetitive patterns
        """
        if not samples:
            return 0.0
        
        signal_scores = []
        
        for sample in samples:
            score = 0.0
            
            # Check for proper sentence structure
            sentences = re.split(r'[.!?]+', sample)
            valid_sentences = [s for s in sentences if len(s.strip()) > 10]
            score += min(len(valid_sentences) / max(len(sentences), 1), 1.0) * 0.3
            
            # Check vocabulary richness (avoid repetitive words)
            words = sample.lower().split()
            if words:
                unique_ratio = len(set(words)) / len(words)
                score += unique_ratio * 0.3
            
            # Penalize excessive special characters or numbers
            alpha_ratio = sum(c.isalpha() or c.isspace() for c in sample) / max(len(sample), 1)
            score += alpha_ratio * 0.2
            
            # Check for proper capitalization and punctuation
            has_proper_caps = bool(re.search(r'[A-Z]', sample))
            has_punctuation = bool(re.search(r'[.!?,;:]', sample))
            score += (has_proper_caps + has_punctuation) * 0.1
            
            signal_scores.append(score)
        
        return np.mean(signal_scores)
    
    def calculate_completeness(self, samples: List[str]) -> float:
        """
        Measure dataset completeness
        - Are samples complete thoughts/documents?
        - Are they truncated or fragmentary?
        """
        if not samples:
            return 0.0
        
        completeness_scores = []
        
        for sample in samples:
            score = 0.0
            
            # Check if sample ends properly
            ends_properly = sample.rstrip().endswith(('.', '!', '?', '"', "'"))
            score += 0.3 if ends_properly else 0.0
            
            # Check minimum length (complete thoughts need space)
            min_length = 50
            score += min(len(sample) / min_length, 1.0) * 0.3
            
            # Check for incomplete markers
            incomplete_markers = ['...', '[truncated]', '[incomplete]', '...']
            has_incomplete = any(marker in sample.lower() for marker in incomplete_markers)
            score += 0.0 if has_incomplete else 0.2
            
            # Check sentence completeness
            sentences = re.split(r'[.!?]+', sample)
            if sentences:
                avg_sentence_len = np.mean([len(s.split()) for s in sentences if s.strip()])
                score += min(avg_sentence_len / 15, 1.0) * 0.2
            
            completeness_scores.append(score)
        
        return np.mean(completeness_scores)
    
    def calculate_repetition(self, samples: List[str]) -> float:
        """
        Calculate repetition score (lower is better)
        Detects near-duplicate content and repetitive patterns
        """
        if not samples:
            return 1.0
        
        # Use hashing to find near-duplicates
        hashes = []
        for sample in samples:
            # Create hash of normalized text
            normalized = re.sub(r'\s+', ' ', sample.lower().strip())
            h = hashlib.md5(normalized.encode()).hexdigest()
            hashes.append(h)
        
        # Calculate duplicate ratio
        unique_ratio = len(set(hashes)) / len(hashes)
        
        # Check for repetitive n-grams within dataset
        ngram_repetition = self._calculate_ngram_repetition(samples)
        
        # Return inverse (so higher is better for consistency)
        repetition_score = 1.0 - ((1.0 - unique_ratio) + ngram_repetition) / 2
        
        return repetition_score
    
    def _calculate_ngram_repetition(self, samples: List[str], n: int = 5) -> float:
        """Calculate repetition of n-grams across dataset"""
        ngrams = []
        
        for sample in samples[:1000]:  # Sample for efficiency
            words = sample.lower().split()
            for i in range(len(words) - n + 1):
                ngram = ' '.join(words[i:i+n])
                ngrams.append(ngram)
        
        if not ngrams:
            return 0.0
        
        counter = Counter(ngrams)
        # Find ngrams that appear more than once
        repeated = sum(1 for count in counter.values() if count > 1)
        
        return repeated / len(counter) if counter else 0.0
    
    def calculate_vocabulary_diversity(self, samples: List[str]) -> float:
        """Calculate vocabulary diversity (type-token ratio)"""
        if not samples:
            return 0.0
        
        all_words = []
        for sample in samples:
            words = re.findall(r'\b\w+\b', sample.lower())
            all_words.extend(words)
        
        if not all_words:
            return 0.0
        
        # Type-token ratio with scaling for large datasets
        unique_words = len(set(all_words))
        total_words = len(all_words)
        
        # Use log-scaled TTR to handle large datasets
        ttr = unique_words / np.sqrt(total_words) if total_words > 0 else 0
        
        return min(ttr / 50, 1.0)  # Normalize
    
    def calculate_length_variance(self, samples: List[str]) -> float:
        """
        Calculate length variance (lower is better for stable training)
        High variance can cause training spikes
        """
        if not samples:
            return 1.0
        
        lengths = [len(sample.split()) for sample in samples]
        
        if not lengths:
            return 1.0
        
        mean_len = np.mean(lengths)
        std_len = np.std(lengths)
        
        # Coefficient of variation (normalized)
        cv = std_len / mean_len if mean_len > 0 else 0
        
        # Return score where lower variance is better (inverse and normalized)
        variance_score = 1.0 / (1.0 + cv)
        
        return variance_score
    
    def analyze_dataset(self, dataset_name: str, split: str = 'train') -> DatasetMetrics:
        """Analyze a single dataset and return metrics"""
        print(f"\nAnalyzing {dataset_name}...")
        
        samples = self.load_dataset_samples(dataset_name, split)
        
        if not samples:
            return DatasetMetrics(
                name=dataset_name,
                signal_to_noise=0.0,
                completeness_score=0.0,
                repetition_score=0.0,
                vocabulary_diversity=0.0,
                length_variance=0.0,
                quality_score=0.0,
                sample_count=0
            )
        
        # Calculate all metrics
        snr = self.calculate_signal_to_noise(samples)
        completeness = self.calculate_completeness(samples)
        repetition = self.calculate_repetition(samples)
        vocab_div = self.calculate_vocabulary_diversity(samples)
        length_var = self.calculate_length_variance(samples)
        
        # Calculate overall quality score (weighted average)
        quality_score = (
            snr * 0.30 +
            completeness * 0.25 +
            repetition * 0.20 +
            vocab_div * 0.15 +
            length_var * 0.10
        )
        
        metrics = DatasetMetrics(
            name=dataset_name,
            signal_to_noise=snr,
            completeness_score=completeness,
            repetition_score=repetition,
            vocabulary_diversity=vocab_div,
            length_variance=length_var,
            quality_score=quality_score,
            sample_count=len(samples)
        )
        
        self.metrics_cache[dataset_name] = metrics
        return metrics


class DatasetMixOptimizer:
    """Finds optimal mixture of datasets"""
    
    def __init__(self, analyzer: DatasetQualityAnalyzer):
        self.analyzer = analyzer
    
    def evaluate_mixture(self, datasets: List[str], weights: List[float]) -> Dict:
        """Evaluate a specific mixture of datasets"""
        if len(datasets) != len(weights):
            raise ValueError("Datasets and weights must have same length")
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        # Get metrics for each dataset
        all_metrics = []
        for dataset_name in datasets:
            if dataset_name in self.analyzer.metrics_cache:
                metrics = self.analyzer.metrics_cache[dataset_name]
            else:
                metrics = self.analyzer.analyze_dataset(dataset_name)
            all_metrics.append(metrics)
        
        # Calculate weighted average metrics
        weighted_snr = sum(m.signal_to_noise * w for m, w in zip(all_metrics, weights))
        weighted_completeness = sum(m.completeness_score * w for m, w in zip(all_metrics, weights))
        weighted_repetition = sum(m.repetition_score * w for m, w in zip(all_metrics, weights))
        weighted_vocab = sum(m.vocabulary_diversity * w for m, w in zip(all_metrics, weights))
        weighted_length_var = sum(m.length_variance * w for m, w in zip(all_metrics, weights))
        
        # Calculate diversity bonus (encourage diverse mixtures)
        diversity_bonus = -np.sum(weights ** 2)  # Negative entropy (maximized when uniform)
        diversity_bonus = (diversity_bonus + 1) / 1  # Normalize
        
        # Calculate mixture quality with stability bonus
        mixture_quality = (
            weighted_snr * 0.30 +
            weighted_completeness * 0.25 +
            weighted_repetition * 0.20 +
            weighted_vocab * 0.15 +
            weighted_length_var * 0.10 +
            diversity_bonus * 0.05
        )
        
        return {
            'mixture_quality': mixture_quality,
            'signal_to_noise': weighted_snr,
            'completeness': weighted_completeness,
            'repetition': weighted_repetition,
            'vocabulary_diversity': weighted_vocab,
            'length_variance': weighted_length_var,
            'diversity_score': diversity_bonus,
            'weights': weights.tolist()
        }
    
    def find_optimal_mixture(self, datasets: List[str], n_iterations: int = 100) -> Dict:
        """Find optimal mixture using random search"""
        print(f"\nSearching for optimal mixture across {n_iterations} iterations...")
        
        best_mixture = None
        best_quality = -float('inf')
        
        for i in range(n_iterations):
            # Generate random weights
            weights = np.random.dirichlet(np.ones(len(datasets)))
            
            # Evaluate mixture
            result = self.evaluate_mixture(datasets, weights)
            
            if result['mixture_quality'] > best_quality:
                best_quality = result['mixture_quality']
                best_mixture = result
                print(f"Iteration {i+1}: New best quality = {best_quality:.4f}")
        
        return best_mixture
    
    def grid_search_mixture(self, datasets: List[str], n_points: int = 10) -> List[Dict]:
        """Exhaustive grid search for small number of datasets"""
        if len(datasets) > 3:
            print("Warning: Grid search with >3 datasets will be slow")
        
        print(f"\nPerforming grid search with {n_points} points per dimension...")
        
        results = []
        
        # Generate grid points
        if len(datasets) == 2:
            for w1 in np.linspace(0.1, 0.9, n_points):
                weights = [w1, 1.0 - w1]
                result = self.evaluate_mixture(datasets, weights)
                result['datasets'] = datasets
                results.append(result)
        
        elif len(datasets) == 3:
            for w1 in np.linspace(0.1, 0.8, n_points):
                for w2 in np.linspace(0.1, 0.9 - w1, n_points):
                    w3 = 1.0 - w1 - w2
                    if w3 >= 0.1:
                        weights = [w1, w2, w3]
                        result = self.evaluate_mixture(datasets, weights)
                        result['datasets'] = datasets
                        results.append(result)
        
        # Sort by quality
        results.sort(key=lambda x: x['mixture_quality'], reverse=True)
        
        return results


def print_metrics(metrics: DatasetMetrics):
    """Pretty print dataset metrics"""
    print(f"\n{'='*60}")
    print(f"Dataset: {metrics.name}")
    print(f"{'='*60}")
    print(f"Samples Analyzed: {metrics.sample_count}")
    print(f"\nQuality Metrics:")
    print(f"  Overall Quality Score:    {metrics.quality_score:.4f}")
    print(f"  Signal-to-Noise Ratio:    {metrics.signal_to_noise:.4f}")
    print(f"  Completeness Score:       {metrics.completeness_score:.4f}")
    print(f"  Repetition Score:         {metrics.repetition_score:.4f}")
    print(f"  Vocabulary Diversity:     {metrics.vocabulary_diversity:.4f}")
    print(f"  Length Variance (stable): {metrics.length_variance:.4f}")
    print(f"{'='*60}")


def print_mixture_result(result: Dict, datasets: List[str]):
    """Pretty print mixture results"""
    print(f"\n{'='*60}")
    print("MIXTURE ANALYSIS")
    print(f"{'='*60}")
    print(f"Overall Mixture Quality: {result['mixture_quality']:.4f}")
    print(f"\nMetrics:")
    print(f"  Signal-to-Noise:      {result['signal_to_noise']:.4f}")
    print(f"  Completeness:         {result['completeness']:.4f}")
    print(f"  Repetition Score:     {result['repetition']:.4f}")
    print(f"  Vocabulary Diversity: {result['vocabulary_diversity']:.4f}")
    print(f"  Length Variance:      {result['length_variance']:.4f}")
    print(f"  Diversity Bonus:      {result['diversity_score']:.4f}")
    print(f"\nOptimal Weights:")
    for dataset, weight in zip(datasets, result['weights']):
        print(f"  {dataset}: {weight:.4f} ({weight*100:.1f}%)")
    print(f"{'='*60}")


# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = DatasetQualityAnalyzer(max_samples=5000)
    
    # Example datasets (replace with your actual dataset names)
    datasets = [
        "openwebtext",
        "c4",
        "wikitext"
    ]
    
    # Analyze individual datasets
    print("\n" + "="*60)
    print("ANALYZING INDIVIDUAL DATASETS")
    print("="*60)
    
    all_metrics = []
    for dataset_name in datasets:
        metrics = analyzer.analyze_dataset(dataset_name)
        all_metrics.append(metrics)
        print_metrics(metrics)
    
    # Find optimal mixture
    optimizer = DatasetMixOptimizer(analyzer)
    
    print("\n" + "="*60)
    print("FINDING OPTIMAL MIXTURE")
    print("="*60)
    
    # Random search
    best_mixture = optimizer.find_optimal_mixture(datasets, n_iterations=50)
    print_mixture_result(best_mixture, datasets)
    
    # Save results
    results = {
        'individual_metrics': [
            {
                'name': m.name,
                'quality_score': m.quality_score,
                'signal_to_noise': m.signal_to_noise,
                'completeness': m.completeness_score,
                'repetition': m.repetition_score,
                'vocabulary_diversity': m.vocabulary_diversity,
                'length_variance': m.length_variance
            }
            for m in all_metrics
        ],
        'optimal_mixture': best_mixture
    }
    
    with open('dataset_analysis_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✓ Results saved to dataset_analysis_results.json")
