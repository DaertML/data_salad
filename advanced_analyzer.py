"""
Advanced LLM Dataset Quality Analyzer
Incorporates metrics from research: DataComp, DSIR, D4, DoReMi, and more
Analyzes datasets for optimal LLM training
"""

import numpy as np
from datasets import load_dataset
from collections import Counter, defaultdict
import re
from typing import List, Dict, Tuple, Optional
import hashlib
from dataclasses import dataclass, asdict
import json
from scipy.stats import entropy, wasserstein_distance
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

@dataclass
class AdvancedDatasetMetrics:
    """Container for comprehensive dataset quality metrics"""
    name: str
    
    # Basic quality metrics
    signal_to_noise: float
    completeness_score: float
    repetition_score: float
    vocabulary_diversity: float
    length_variance: float
    
    # Advanced metrics from research
    perplexity_score: float  # Lower = more coherent (proxy)
    topic_diversity: float  # Based on TF-IDF clustering
    toxicity_estimate: float  # Heuristic-based toxicity
    pii_risk_score: float  # Personal info detection
    educational_value: float  # Question/explanation patterns
    
    # Data quality indicators (from DataComp)
    formatting_quality: float  # Proper structure
    coherence_score: float  # Logical flow
    information_density: float  # Content per token
    
    # Distribution metrics (from DSIR/DoReMi)
    domain_balance: float  # How well-distributed
    difficulty_distribution: float  # Mix of easy/hard samples
    
    # Training stability predictors
    outlier_ratio: float  # Extreme length samples
    truncation_rate: float  # Incomplete samples
    deduplication_need: float  # How much dedup needed
    
    # Overall scores
    quality_score: float
    training_suitability: float  # Predicted training stability
    sample_count: int


class AdvancedDatasetAnalyzer:
    """Advanced dataset analyzer with research-based metrics"""
    
    def __init__(self, max_samples: int = 10000):
        self.max_samples = max_samples
        self.metrics_cache = {}
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
    def load_dataset_samples(self, dataset_name: str, split: str = 'train') -> List[str]:
        """Load samples from HuggingFace dataset"""
        try:
            ds = load_dataset(dataset_name, split=split, streaming=True)
            samples = []
            
            for i, example in enumerate(ds):
                if i >= self.max_samples:
                    break
                
                text = self._extract_text(example)
                if text and len(text.strip()) > 10:
                    samples.append(text)
            
            print(f"Loaded {len(samples)} samples from {dataset_name}")
            return samples
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
            return []
    
    def _extract_text(self, example: dict) -> str:
        """Extract text from dataset example"""
        text_fields = ['text', 'content', 'article', 'body', 'prompt', 'completion', 
                      'input', 'output', 'question', 'answer', 'instruction', 'response']
        
        for field in text_fields:
            if field in example and example[field]:
                return str(example[field])
        
        if 'messages' in example:
            return ' '.join([m.get('content', '') for m in example['messages']])
        
        return ' '.join([str(v) for v in example.values() if isinstance(v, str)])
    
    def calculate_signal_to_noise(self, samples: List[str]) -> float:
        """Enhanced signal-to-noise with better heuristics"""
        if not samples:
            return 0.0
        
        signal_scores = []
        
        for sample in samples:
            score = 0.0
            
            # Sentence structure quality
            sentences = re.split(r'[.!?]+', sample)
            valid_sentences = [s for s in sentences if 5 < len(s.strip().split()) < 100]
            score += min(len(valid_sentences) / max(len(sentences), 1), 1.0) * 0.25
            
            # Vocabulary richness
            words = re.findall(r'\b\w+\b', sample.lower())
            if words:
                unique_ratio = len(set(words)) / len(words)
                score += unique_ratio * 0.25
            
            # Character quality
            alpha_ratio = sum(c.isalpha() or c.isspace() for c in sample) / max(len(sample), 1)
            score += alpha_ratio * 0.15
            
            # Proper formatting
            has_caps = bool(re.search(r'[A-Z]', sample))
            has_punct = bool(re.search(r'[.!?,;:]', sample))
            proper_spacing = not bool(re.search(r'\s{3,}', sample))
            score += (has_caps + has_punct + proper_spacing) / 3 * 0.20
            
            # No excessive repetition of characters
            no_char_spam = not bool(re.search(r'(.)\1{4,}', sample))
            score += 0.15 if no_char_spam else 0.0
            
            signal_scores.append(score)
        
        return np.mean(signal_scores)
    
    def calculate_perplexity_proxy(self, samples: List[str]) -> float:
        """
        Proxy for perplexity (lower = more coherent)
        Based on character/word n-gram probabilities
        """
        if not samples:
            return 1.0
        
        # Character-level entropy as perplexity proxy
        all_text = ' '.join(samples[:1000])
        char_counts = Counter(all_text.lower())
        total_chars = sum(char_counts.values())
        
        if total_chars == 0:
            return 1.0
        
        probs = np.array([count / total_chars for count in char_counts.values()])
        char_entropy = entropy(probs)
        
        # Normalize to 0-1 range (higher is better for us)
        # Lower entropy = more predictable = better quality
        normalized_score = 1.0 / (1.0 + char_entropy / 5.0)
        
        return normalized_score
    
    def calculate_topic_diversity(self, samples: List[str]) -> float:
        """
        Topic diversity using TF-IDF vectors
        From DataComp and other research
        """
        if len(samples) < 10:
            return 0.0
        
        try:
            # Limit samples for efficiency
            sample_subset = samples[:min(1000, len(samples))]
            
            # Create TF-IDF vectors
            tfidf_matrix = self.vectorizer.fit_transform(sample_subset)
            
            # Calculate pairwise diversity (average cosine distance)
            from sklearn.metrics.pairwise import cosine_similarity
            similarities = cosine_similarity(tfidf_matrix)
            
            # Average distance (1 - similarity)
            avg_distance = 1.0 - np.mean(similarities[np.triu_indices_from(similarities, k=1)])
            
            return float(avg_distance)
        except:
            # Fallback: simple word diversity
            all_words = set()
            for sample in samples[:1000]:
                all_words.update(re.findall(r'\b\w+\b', sample.lower()))
            
            return min(len(all_words) / 10000, 1.0)
    
    def calculate_toxicity_estimate(self, samples: List[str]) -> float:
        """
        Heuristic toxicity estimation
        Returns score where higher = less toxic (inverted)
        """
        toxic_patterns = [
            r'\b(hate|stupid|idiot|dumb|kill|die|worst)\b',
            r'\b(suck|terrible|awful|horrible|disgusting)\b',
            r'[!]{3,}',  # Excessive exclamation
            r'[A-Z]{10,}',  # Excessive caps
        ]
        
        toxic_count = 0
        total_checks = 0
        
        for sample in samples[:1000]:
            lower_sample = sample.lower()
            total_checks += 1
            
            for pattern in toxic_patterns:
                if re.search(pattern, lower_sample):
                    toxic_count += 0.25  # Partial point per pattern
        
        toxicity_rate = toxic_count / max(total_checks, 1)
        
        # Return inverted (higher = better)
        return 1.0 - min(toxicity_rate, 1.0)
    
    def calculate_pii_risk(self, samples: List[str]) -> float:
        """
        PII risk detection (emails, phone numbers, SSN patterns)
        Returns score where higher = less PII (safer)
        """
        pii_patterns = [
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # Phone
            r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
            r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b',  # Credit card
        ]
        
        pii_count = 0
        total_samples = len(samples[:1000])
        
        for sample in samples[:1000]:
            for pattern in pii_patterns:
                if re.search(pattern, sample):
                    pii_count += 1
                    break  # Count once per sample
        
        pii_rate = pii_count / max(total_samples, 1)
        
        # Return inverted score (higher = safer)
        return 1.0 - min(pii_rate, 1.0)
    
    def calculate_educational_value(self, samples: List[str]) -> float:
        """
        Educational content detection (Q&A, explanations, reasoning)
        Based on question patterns, explanation markers
        """
        educational_markers = [
            r'\b(how|why|what|when|where|which|explain|because|therefore)\b',
            r'\b(first|second|third|finally|however|furthermore)\b',
            r'\b(example|instance|such as|for instance)\b',
            r'\?',  # Questions
            r'\b(step|process|method|approach)\b',
        ]
        
        educational_scores = []
        
        for sample in samples[:1000]:
            lower_sample = sample.lower()
            score = 0.0
            
            for pattern in educational_markers:
                matches = len(re.findall(pattern, lower_sample))
                score += min(matches * 0.1, 0.5)
            
            # Bonus for structured content
            if re.search(r'\n\s*[-*•]|\d+\.', sample):
                score += 0.3
            
            educational_scores.append(min(score, 1.0))
        
        return np.mean(educational_scores)
    
    def calculate_formatting_quality(self, samples: List[str]) -> float:
        """
        Formatting quality: proper paragraphs, spacing, structure
        """
        quality_scores = []
        
        for sample in samples:
            score = 0.0
            
            # Proper paragraph breaks
            paragraphs = sample.split('\n\n')
            if 1 < len(paragraphs) < 20:
                score += 0.3
            
            # No excessive whitespace
            if not re.search(r'\n{4,}|\s{5,}', sample):
                score += 0.2
            
            # Balanced punctuation
            punct_ratio = len(re.findall(r'[.!?]', sample)) / max(len(sample.split()), 1)
            if 0.05 < punct_ratio < 0.3:
                score += 0.2
            
            # No markdown artifacts (if not intentional)
            has_clean_format = not bool(re.search(r'#{3,}|```|<[^>]+>', sample))
            score += 0.3 if has_clean_format else 0.0
            
            quality_scores.append(score)
        
        return np.mean(quality_scores)
    
    def calculate_coherence_score(self, samples: List[str]) -> float:
        """
        Coherence: logical flow, connected ideas
        Measured by discourse markers and sentence connectivity
        """
        coherence_scores = []
        
        discourse_markers = [
            r'\b(however|moreover|furthermore|therefore|thus|consequently)\b',
            r'\b(first|second|finally|additionally|also)\b',
            r'\b(in contrast|on the other hand|similarly|likewise)\b',
        ]
        
        for sample in samples[:1000]:
            score = 0.0
            sentences = re.split(r'[.!?]+', sample)
            
            if len(sentences) < 2:
                coherence_scores.append(0.3)
                continue
            
            # Check for discourse markers
            lower_sample = sample.lower()
            for pattern in discourse_markers:
                if re.search(pattern, lower_sample):
                    score += 0.3
            
            # Check sentence length consistency (not too varied)
            sent_lengths = [len(s.split()) for s in sentences if s.strip()]
            if sent_lengths:
                cv = np.std(sent_lengths) / max(np.mean(sent_lengths), 1)
                score += 0.4 if cv < 1.5 else 0.2
            
            # Check for pronoun references (indicates continuity)
            pronouns = len(re.findall(r'\b(it|they|this|that|these|those)\b', lower_sample))
            score += min(pronouns * 0.05, 0.3)
            
            coherence_scores.append(min(score, 1.0))
        
        return np.mean(coherence_scores)
    
    def calculate_information_density(self, samples: List[str]) -> float:
        """
        Information density: content per token
        Based on unique words, entities, and meaningful content ratio
        """
        density_scores = []
        
        for sample in samples[:1000]:
            words = re.findall(r'\b\w+\b', sample.lower())
            
            if not words:
                density_scores.append(0.0)
                continue
            
            # Unique word ratio
            unique_ratio = len(set(words)) / len(words)
            
            # Long word ratio (proxy for complex content)
            long_words = [w for w in words if len(w) > 6]
            long_word_ratio = len(long_words) / len(words)
            
            # Named entity proxy (capitalized words)
            entities = len(re.findall(r'\b[A-Z][a-z]+\b', sample))
            entity_density = entities / len(words)
            
            density = (unique_ratio * 0.4 + long_word_ratio * 0.4 + 
                      min(entity_density, 0.2) * 0.2)
            
            density_scores.append(density)
        
        return np.mean(density_scores)
    
    def calculate_domain_balance(self, samples: List[str]) -> float:
        """
        Domain balance: how evenly distributed across topics
        Using simple keyword-based domain detection
        """
        domains = {
            'technical': r'\b(code|function|algorithm|system|software|data)\b',
            'scientific': r'\b(study|research|experiment|hypothesis|theory)\b',
            'narrative': r'\b(story|character|plot|scene|chapter)\b',
            'conversational': r'\b(i think|you know|well|actually|basically)\b',
            'academic': r'\b(furthermore|however|therefore|analysis|methodology)\b',
        }
        
        domain_counts = defaultdict(int)
        
        for sample in samples[:1000]:
            lower_sample = sample.lower()
            for domain, pattern in domains.items():
                if re.search(pattern, lower_sample):
                    domain_counts[domain] += 1
        
        if not domain_counts:
            return 0.5  # Neutral
        
        # Calculate entropy (higher = more balanced)
        total = sum(domain_counts.values())
        probs = [count / total for count in domain_counts.values()]
        domain_entropy = entropy(probs)
        
        # Normalize
        max_entropy = np.log(len(domains))
        return domain_entropy / max_entropy if max_entropy > 0 else 0.5
    
    def calculate_difficulty_distribution(self, samples: List[str]) -> float:
        """
        Difficulty distribution: mix of simple and complex content
        Based on readability proxies
        """
        difficulties = []
        
        for sample in samples[:1000]:
            words = re.findall(r'\b\w+\b', sample)
            sentences = re.split(r'[.!?]+', sample)
            
            if not words or not sentences:
                continue
            
            # Average word length
            avg_word_len = np.mean([len(w) for w in words])
            
            # Average sentence length
            avg_sent_len = len(words) / max(len(sentences), 1)
            
            # Difficulty score (higher = more difficult)
            difficulty = (avg_word_len / 10 + avg_sent_len / 30) / 2
            difficulties.append(min(difficulty, 1.0))
        
        if not difficulties:
            return 0.5
        
        # Good distribution has variety (measured by std dev)
        std = np.std(difficulties)
        return min(std * 2, 1.0)  # Normalize
    
    def calculate_outlier_ratio(self, samples: List[str]) -> float:
        """
        Outlier detection: samples with extreme lengths
        Returns inverted score (higher = fewer outliers)
        """
        lengths = [len(s.split()) for s in samples]
        
        if not lengths:
            return 1.0
        
        q1, q3 = np.percentile(lengths, [25, 75])
        iqr = q3 - q1
        
        lower_bound = q1 - 3 * iqr
        upper_bound = q3 + 3 * iqr
        
        outliers = sum(1 for l in lengths if l < lower_bound or l > upper_bound)
        outlier_ratio = outliers / len(lengths)
        
        # Return inverted (higher = better)
        return 1.0 - min(outlier_ratio, 1.0)
    
    def calculate_truncation_rate(self, samples: List[str]) -> float:
        """
        Detect truncated samples
        Returns inverted score (higher = fewer truncations)
        """
        truncation_indicators = [
            lambda s: not s.rstrip().endswith(('.', '!', '?', '"', "'")),
            lambda s: '...' in s[-20:],
            lambda s: '[truncated]' in s.lower(),
            lambda s: len(s.split()) < 5,  # Too short
        ]
        
        truncated = 0
        for sample in samples:
            if any(indicator(sample) for indicator in truncation_indicators):
                truncated += 1
        
        truncation_rate = truncated / len(samples)
        
        # Return inverted
        return 1.0 - truncation_rate
    
    def calculate_deduplication_need(self, samples: List[str]) -> float:
        """
        Estimate how much deduplication is needed
        Returns inverted score (higher = less dedup needed)
        """
        # Use substring matching for near-duplicates
        hashes = []
        for sample in samples:
            # Create multiple hashes (shingles)
            words = sample.lower().split()
            if len(words) >= 5:
                # 5-gram hashing
                for i in range(len(words) - 4):
                    shingle = ' '.join(words[i:i+5])
                    h = hashlib.md5(shingle.encode()).hexdigest()
                    hashes.append(h)
        
        if not hashes:
            return 1.0
        
        # Count duplicate shingles
        hash_counts = Counter(hashes)
        duplicates = sum(1 for count in hash_counts.values() if count > 1)
        
        dedup_rate = duplicates / len(hash_counts)
        
        # Return inverted
        return 1.0 - min(dedup_rate, 1.0)
    
    def calculate_completeness(self, samples: List[str]) -> float:
        """Enhanced completeness metric"""
        if not samples:
            return 0.0
        
        completeness_scores = []
        
        for sample in samples:
            score = 0.0
            
            # Proper ending
            ends_properly = sample.rstrip().endswith(('.', '!', '?', '"', "'"))
            score += 0.25 if ends_properly else 0.0
            
            # Adequate length
            word_count = len(sample.split())
            score += min(word_count / 50, 1.0) * 0.25
            
            # No incomplete markers
            incomplete_markers = ['...', '[truncated]', '[incomplete]']
            has_incomplete = any(marker in sample.lower() for marker in incomplete_markers)
            score += 0.0 if has_incomplete else 0.25
            
            # Sentence completeness
            sentences = [s.strip() for s in re.split(r'[.!?]+', sample) if s.strip()]
            if sentences:
                avg_sent_len = np.mean([len(s.split()) for s in sentences])
                score += min(avg_sent_len / 20, 1.0) * 0.25
            
            completeness_scores.append(score)
        
        return np.mean(completeness_scores)
    
    def calculate_repetition_score(self, samples: List[str]) -> float:
        """Enhanced repetition detection"""
        if not samples:
            return 1.0
        
        # Exact duplicates
        hashes = [hashlib.md5(s.lower().strip().encode()).hexdigest() for s in samples]
        unique_ratio = len(set(hashes)) / len(hashes)
        
        # N-gram repetition
        ngram_rep = self._calculate_ngram_repetition(samples)
        
        # Combined score (higher = less repetition)
        repetition_score = (unique_ratio + (1.0 - ngram_rep)) / 2
        
        return repetition_score
    
    def _calculate_ngram_repetition(self, samples: List[str], n: int = 5) -> float:
        """Calculate n-gram repetition rate"""
        ngrams = []
        
        for sample in samples[:1000]:
            words = sample.lower().split()
            for i in range(len(words) - n + 1):
                ngram = ' '.join(words[i:i+n])
                ngrams.append(ngram)
        
        if not ngrams:
            return 0.0
        
        counter = Counter(ngrams)
        repeated = sum(1 for count in counter.values() if count > 1)
        
        return repeated / len(counter) if counter else 0.0
    
    def calculate_vocabulary_diversity(self, samples: List[str]) -> float:
        """Enhanced vocabulary diversity"""
        if not samples:
            return 0.0
        
        all_words = []
        for sample in samples:
            words = re.findall(r'\b\w+\b', sample.lower())
            all_words.extend(words)
        
        if not all_words:
            return 0.0
        
        unique_words = len(set(all_words))
        total_words = len(all_words)
        
        # Log-scaled TTR
        ttr = unique_words / np.sqrt(total_words) if total_words > 0 else 0
        
        return min(ttr / 50, 1.0)
    
    def calculate_length_variance(self, samples: List[str]) -> float:
        """Enhanced length variance (lower variance = more stable)"""
        if not samples:
            return 1.0
        
        lengths = [len(sample.split()) for sample in samples]
        
        if not lengths:
            return 1.0
        
        mean_len = np.mean(lengths)
        std_len = np.std(lengths)
        
        cv = std_len / mean_len if mean_len > 0 else 0
        
        # Return normalized score (higher = better)
        variance_score = 1.0 / (1.0 + cv)
        
        return variance_score
    
    def analyze_dataset(self, dataset_name: str, split: str = 'train') -> AdvancedDatasetMetrics:
        """Comprehensive dataset analysis with all metrics"""
        print(f"\n{'='*70}")
        print(f"Analyzing: {dataset_name}")
        print(f"{'='*70}")
        
        samples = self.load_dataset_samples(dataset_name, split)
        
        if not samples:
            return self._empty_metrics(dataset_name)
        
        print("Calculating metrics...")
        
        # Basic metrics
        print("  - Signal-to-noise ratio...")
        snr = self.calculate_signal_to_noise(samples)
        
        print("  - Completeness...")
        completeness = self.calculate_completeness(samples)
        
        print("  - Repetition detection...")
        repetition = self.calculate_repetition_score(samples)
        
        print("  - Vocabulary diversity...")
        vocab_div = self.calculate_vocabulary_diversity(samples)
        
        print("  - Length variance...")
        length_var = self.calculate_length_variance(samples)
        
        # Advanced metrics
        print("  - Perplexity proxy...")
        perplexity = self.calculate_perplexity_proxy(samples)
        
        print("  - Topic diversity...")
        topic_div = self.calculate_topic_diversity(samples)
        
        print("  - Toxicity estimation...")
        toxicity = self.calculate_toxicity_estimate(samples)
        
        print("  - PII risk...")
        pii_risk = self.calculate_pii_risk(samples)
        
        print("  - Educational value...")
        edu_value = self.calculate_educational_value(samples)
        
        print("  - Formatting quality...")
        formatting = self.calculate_formatting_quality(samples)
        
        print("  - Coherence...")
        coherence = self.calculate_coherence_score(samples)
        
        print("  - Information density...")
        info_density = self.calculate_information_density(samples)
        
        print("  - Domain balance...")
        domain_balance = self.calculate_domain_balance(samples)
        
        print("  - Difficulty distribution...")
        difficulty_dist = self.calculate_difficulty_distribution(samples)
        
        print("  - Outlier detection...")
        outlier_ratio = self.calculate_outlier_ratio(samples)
        
        print("  - Truncation detection...")
        truncation = self.calculate_truncation_rate(samples)
        
        print("  - Deduplication need...")
        dedup_need = self.calculate_deduplication_need(samples)
        
        # Calculate composite scores
        quality_score = (
            snr * 0.15 +
            completeness * 0.10 +
            repetition * 0.10 +
            perplexity * 0.10 +
            toxicity * 0.08 +
            pii_risk * 0.08 +
            formatting * 0.08 +
            coherence * 0.10 +
            info_density * 0.08 +
            vocab_div * 0.07 +
            edu_value * 0.06
        )
        
        training_suitability = (
            quality_score * 0.40 +
            length_var * 0.15 +
            outlier_ratio * 0.15 +
            truncation * 0.10 +
            dedup_need * 0.10 +
            domain_balance * 0.05 +
            difficulty_dist * 0.05
        )
        
        metrics = AdvancedDatasetMetrics(
            name=dataset_name,
            signal_to_noise=snr,
            completeness_score=completeness,
            repetition_score=repetition,
            vocabulary_diversity=vocab_div,
            length_variance=length_var,
            perplexity_score=perplexity,
            topic_diversity=topic_div,
            toxicity_estimate=toxicity,
            pii_risk_score=pii_risk,
            educational_value=edu_value,
            formatting_quality=formatting,
            coherence_score=coherence,
            information_density=info_density,
            domain_balance=domain_balance,
            difficulty_distribution=difficulty_dist,
            outlier_ratio=outlier_ratio,
            truncation_rate=truncation,
            deduplication_need=dedup_need,
            quality_score=quality_score,
            training_suitability=training_suitability,
            sample_count=len(samples)
        )
        
        self.metrics_cache[dataset_name] = metrics
        print("✓ Analysis complete!")
        
        return metrics
    
    def _empty_metrics(self, dataset_name: str) -> AdvancedDatasetMetrics:
        """Return empty metrics for failed datasets"""
        return AdvancedDatasetMetrics(
            name=dataset_name,
            signal_to_noise=0.0, completeness_score=0.0, repetition_score=0.0,
            vocabulary_diversity=0.0, length_variance=0.0, perplexity_score=0.0,
            topic_diversity=0.0, toxicity_estimate=0.0, pii_risk_score=0.0,
            educational_value=0.0, formatting_quality=0.0, coherence_score=0.0,
            information_density=0.0, domain_balance=0.0, difficulty_distribution=0.0,
            outlier_ratio=0.0, truncation_rate=0.0, deduplication_need=0.0,
            quality_score=0.0, training_suitability=0.0, sample_count=0
        )


class DatasetMixOptimizer:
    """Find optimal dataset mixtures"""
    
    def __init__(self, analyzer: AdvancedDatasetAnalyzer):
        self.analyzer = analyzer
    
    def evaluate_mixture(self, datasets: List[str], weights: List[float]) -> Dict:
        """Evaluate specific mixture"""
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        all_metrics = []
        for ds in datasets:
            if ds in self.analyzer.metrics_cache:
                metrics = self.analyzer.metrics_cache[ds]
            else:
                metrics = self.analyzer.analyze_dataset(ds)
            all_metrics.append(metrics)
        
        # Weighted averages for all metrics
        result = {
            'quality_score': sum(m.quality_score * w for m, w in zip(all_metrics, weights)),
            'training_suitability': sum(m.training_suitability * w for m, w in zip(all_metrics, weights)),
            'signal_to_noise': sum(m.signal_to_noise * w for m, w in zip(all_metrics, weights)),
            'completeness': sum(m.completeness_score * w for m, w in zip(all_metrics, weights)),
            'repetition': sum(m.repetition_score * w for m, w in zip(all_metrics, weights)),
            'coherence': sum(m.coherence_score * w for m, w in zip(all_metrics, weights)),
            'toxicity': sum(m.toxicity_estimate * w for m, w in zip(all_metrics, weights)),
            'pii_safety': sum(m.pii_risk_score * w for m, w in zip(all_metrics, weights)),
            'domain_balance': sum(m.domain_balance * w for m, w in zip(all_metrics, weights)),
            'weights': weights.tolist()
        }
        
        # Diversity bonus
        diversity_bonus = -np.sum(weights ** 2)
        diversity_bonus = (diversity_bonus + 1) / 1
        result['diversity_bonus'] = diversity_bonus
        result['mixture_score'] = result['training_suitability'] * 0.7 + diversity_bonus * 0.3
        
        return result
    
    def find_optimal_mixture(self, datasets: List[str], n_iterations: int = 200) -> Dict:
        """Find optimal mixture using random search"""
        print(f"\nOptimizing mixture over {n_iterations} iterations...")
        
        best_mixture = None
        best_score = -float('inf')
        
        for i in range(n_iterations):
            weights = np.random.dirichlet(np.ones(len(datasets)))
            result = self.evaluate_mixture(datasets, weights)
            
            if result['mixture_score'] > best_score:
                best_score = result['mixture_score']
                best_mixture = result
                print(f"  Iter {i+1}: New best = {best_score:.4f}")
        
        return best_mixture


def print_advanced_metrics(metrics: AdvancedDatasetMetrics):
    """Pretty print all metrics"""
    print(f"\n{'='*70}")
    print(f"Dataset: {metrics.name}")
    print(f"{'='*70}")
    print(f"Samples: {metrics.sample_count}")
    print(f"\n📊 OVERALL SCORES:")
    print(f"  Quality Score:         {metrics.quality_score:.4f} ⭐")
    print(f"  Training Suitability:  {metrics.training_suitability:.4f} 🎯")
    
    print(f"\n📝 CONTENT QUALITY:")
    print(f"  Signal-to-Noise:       {metrics.signal_to_noise:.4f}")
    print(f"  Completeness:          {metrics.completeness_score:.4f}")
    print(f"  Coherence:             {metrics.coherence_score:.4f}")
    print(f"  Info Density:          {metrics.information_density:.4f}")
    print(f"  Formatting:            {metrics.formatting_quality:.4f}")
    
    print(f"\n🔍 DIVERSITY & COMPLEXITY:")
    print(f"  Vocabulary Diversity:  {metrics.vocabulary_diversity:.4f}")
    print(f"  Topic Diversity:       {metrics.topic_diversity:.4f}")
    print(f"  Domain Balance:        {metrics.domain_balance:.4f}")
    print(f"  Difficulty Range:      {metrics.difficulty_distribution:.4f}")
    
    print(f"\n⚡ TRAINING STABILITY:")
    print(f"  Length Variance:       {metrics.length_variance:.4f}")
    print(f"  Outlier Ratio:         {metrics.outlier_ratio:.4f}")
    print(f"  Repetition Score:      {metrics.repetition_score:.4f}")
    print(f"  Dedup Need:            {metrics.deduplication_need:.4f}")
    print(f"  Truncation Rate:       {metrics.truncation_rate:.4f}")
    
    print(f"\n🛡️ SAFETY & QUALITY:")
    print(f"  Toxicity (inverted):   {metrics.toxicity_estimate:.4f}")
    print(f"  PII Safety:            {metrics.pii_risk_score:.4f}")
    print(f"  Perplexity Score:      {metrics.perplexity_score:.4f}")
    print(f"  Educational Value:     {metrics.educational_value:.4f}")
    print(f"{'='*70}")


def print_mixture(result: Dict, datasets: List[str]):
    """Pretty print mixture results"""
    print(f"\n{'='*70}")
    print("🎯 OPTIMAL MIXTURE FOUND")
    print(f"{'='*70}")
    print(f"Mixture Score: {result['mixture_score']:.4f} ⭐")
    print(f"Training Suitability: {result['training_suitability']:.4f}")
    print(f"Quality Score: {result['quality_score']:.4f}")
    print(f"\n📊 Key Metrics:")
    print(f"  Signal-to-Noise:  {result['signal_to_noise']:.4f}")
    print(f"  Coherence:        {result['coherence']:.4f}")
    print(f"  Domain Balance:   {result['domain_balance']:.4f}")
    print(f"  Diversity Bonus:  {result['diversity_bonus']:.4f}")
    print(f"\n⚖️ Optimal Weights:")
    for ds, w in zip(datasets, result['weights']):
        bar = '█' * int(w * 50)
        print(f"  {ds:30s} {w:6.2%} {bar}")
    print(f"{'='*70}")


if __name__ == "__main__":
    # Initialize
    analyzer = AdvancedDatasetAnalyzer(max_samples=5000)
    
    # Example datasets
    datasets = [
        "wikitext",
        "c4", 
        "openwebtext"
    ]
    
    print("\n" + "="*70)
    print("ADVANCED DATASET QUALITY ANALYSIS")
    print("="*70)
    
    # Analyze each dataset
    all_metrics = []
    for ds in datasets:
        metrics = analyzer.analyze_dataset(ds)
        all_metrics.append(metrics)
        print_advanced_metrics(metrics)
    
    # Optimize mixture
    optimizer = DatasetMixOptimizer(analyzer)
    best_mix = optimizer.find_optimal_mixture(datasets, n_iterations=100)
    print_mixture(best_mix, datasets)
    
    # Save results
    results = {
        'individual_metrics': [asdict(m) for m in all_metrics],
        'optimal_mixture': best_mix
    }
    
    with open('advanced_dataset_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✓ Results saved to advanced_dataset_analysis.json")
