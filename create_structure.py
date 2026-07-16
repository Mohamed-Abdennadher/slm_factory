import os

tree = [
    "./.env.example",
    "./configs/mlflow_config.yaml",
    "./configs/tags.yaml",
    "./configs/use_cases/classification.yaml",
    "./configs/use_cases/generation.yaml",
    "./configs/use_cases/extraction.yaml",
    "./src/mlops_tracking/__init__.py",
    "./src/mlops_tracking/tracking/__init__.py",
    "./src/mlops_tracking/tracking/setup.py",
    "./src/mlops_tracking/tracking/tags.py",
    "./src/mlops_tracking/evaluators/__init__.py",
    "./src/mlops_tracking/evaluators/classification.py",
    "./src/mlops_tracking/evaluators/generation.py",
    "./src/mlops_tracking/evaluators/extraction.py",
    "./src/mlops_tracking/scorers/__init__.py",
    "./src/mlops_tracking/scorers/extraction_scorers.py",
    "./src/mlops_tracking/scorers/generation_scorers.py",
    "./src/mlops_tracking/scorers/classification_metrics.py",
    "./src/mlops_tracking/datasets/__init__.py",
    "./src/mlops_tracking/datasets/golden_dataset_loader.py",
    "./src/mlops_tracking/datasets/schema.py",
    "./src/mlops_tracking/utils/__init__.py",
    "./src/mlops_tracking/utils/logging_config.py",
    "./src/mlops_tracking/utils/io.py",
    "./pipelines/__init__.py",
    "./pipelines/classification_pipeline.py",
    "./pipelines/generation_pipeline.py",
    "./pipelines/extraction_pipeline.py",
    "./data/golden/financial_pipeline_golden_dataset_unified.json",
    "./data/raw/.gitkeep",
    "./notebooks/docling_surya_extraction.ipynb",
    "./notebooks/qwen_baseline_eval.ipynb",
    "./tests/__init__.py",
    "./tests/test_evaluators/__init__.py",
    "./tests/test_scorers/__init__.py",
]

for filepath in tree:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if not os.path.exists(filepath):
        with open(filepath, 'w') as f:
            pass
