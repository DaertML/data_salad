# Step 1: Analyze datasets
from advanced_analyzer import AdvancedDatasetAnalyzer
analyzer = AdvancedDatasetAnalyzer(max_samples=5000)
metrics = analyzer.analyze_dataset("junelee/wizard_vicuna_70k")

# Step 2: Train models on mixtures
from model_training import DataMixTrainer
trainer = DataMixTrainer()
results = trainer.compare_mixtures(
    dataset_names=['vicgalle/alpaca-gpt4', 'qgallouedec/rick-physics-grpo'],
    mixture_configs=[
        ("mix1", [0.5, 0.5]),
        ("mix2", [0.7, 0.3]),
    ],
    num_epochs=3
)

# Step 3: Find best mixture!
best = max(results, key=lambda m: m.overall_score)
print(f"Best mixture: {best.dataset_weights}")
