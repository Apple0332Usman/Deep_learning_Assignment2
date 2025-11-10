"""
Script to evaluate saved models (.pt files) and generate complete visualizations.

This script:
1. Loads both BiLSTM and Attention Encoder models from saved checkpoints
2. Evaluates them on the test set
3. Calculates all metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC)
4. Saves complete results to results_summary.json
5. Generates visualizations
"""

import os
import json
import torch
from main import LegalClauseSimilarityPipeline
from models import BiLSTMSimilarityModel, AttentionEncoderSimilarityModel
from trainer import ModelTrainer
from evaluator import ModelEvaluator

def evaluate_saved_models(num_pairs: int = 100000, batch_size: int = 32):
    """Evaluate both saved models and generate complete results."""
    
    pipeline = LegalClauseSimilarityPipeline()
    
    print("=" * 80)
    print("Evaluating Saved Models")
    print("=" * 80)
    
    # Load and preprocess data once
    print("\n[1/4] Loading and preprocessing data...")
    data_splits = pipeline.load_and_preprocess_data(num_pairs=num_pairs)
    X_test, y_test = data_splits['test']
    
    vocab_size = pipeline.preprocessor.get_vocab_size()
    results_dir = pipeline.results_dir
    device = pipeline.device
    
    # Model configurations
    model_configs = {
        'BiLSTM': {
            'checkpoint': os.path.join(results_dir, 'models', 'bilstm_best_final.pt'),
            'class': BiLSTMSimilarityModel,
            'params': {
                'embedding_dim': 128,
                'lstm_units': 128,
                'max_length': 512,
                'dropout_rate': 0.3
            }
        },
        'Attention Encoder': {
            'checkpoint': os.path.join(results_dir, 'models', 'attention_encoder_best.pt'),
            'class': AttentionEncoderSimilarityModel,
            'params': {
                'embedding_dim': 128,
                'encoder_units': 128,
                'num_heads': 8,
                'max_length': 512,
                'dropout_rate': 0.5,
                'num_layers': 1
            }
        }
    }
    
    all_metrics = {}
    all_examples = {}
    
    # Evaluate each model
    for model_name, config in model_configs.items():
        print(f"\n[2/4] Evaluating {model_name}...")
        checkpoint_path = config['checkpoint']
        
        if not os.path.exists(checkpoint_path):
            print(f"[!] Warning: Checkpoint not found: {checkpoint_path}")
            print(f"    Skipping {model_name}")
            continue
        
        # Build model
        model = config['class'](vocab_size=vocab_size, **config['params'])
        model = model.to(device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] Loaded checkpoint: {checkpoint_path}")
        
        # Evaluate
        trainer = ModelTrainer(model, model_name, device, save_dir=os.path.join(results_dir, "models"))
        y_pred_proba = trainer.predict((X_test[0], X_test[1]))
        
        evaluator = ModelEvaluator(y_test, y_pred_proba)
        metrics = evaluator.calculate_all_metrics()
        
        print("\n" + evaluator.get_metrics_summary())
        
        # Get examples
        examples = evaluator.find_examples(
            data_splits['test_pairs'],
            num_examples=5
        )
        
        all_metrics[model_name] = metrics
        all_examples[model_name] = examples
        
        pipeline.results[model_name] = {
            'metrics': metrics,
            'examples': examples,
            'predictions': y_pred_proba.tolist(),
            'true_labels': y_test.tolist()
        }
    
    # Save results
    print(f"\n[3/4] Saving results to {results_dir}/results_summary.json...")
    results_summary = {
        'histories': {},  # No training histories from saved models
        'metrics': all_metrics,
        'examples': all_examples
    }
    
    with open(f"{results_dir}/results_summary.json", 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    print(f"[OK] Results saved!")
    
    # Generate visualizations
    print(f"\n[4/4] Generating visualizations...")
    import sys
    import argparse
    
    # Import visualization functions
    from visualize_results import print_metrics, plot_metrics_bar, plot_confusion_matrix, ensure_dir
    
    output_dir = os.path.join(results_dir, 'visualizations')
    ensure_dir(output_dir)
    
    # Print metrics summary
    print_metrics(all_metrics)
    
    # Generate plots
    plot_metrics_bar(all_metrics, output_dir)
    
    for model_name, metrics in all_metrics.items():
        cm = metrics.get("confusion_matrix", [])
        if cm:
            import numpy as np
            plot_confusion_matrix(np.array(cm), model_name, output_dir)
    
    print(f"\n[OK] Visualizations saved to: {output_dir}")
    
    print("\n" + "=" * 80)
    print("Evaluation Complete!")
    print("=" * 80)
    print(f"\nResults saved to: {results_dir}/results_summary.json")
    print(f"Visualizations saved to: {results_dir}/visualizations/")
    print("\nGenerated visualizations:")
    print("  - Metrics comparison bar chart")
    print("  - Confusion matrices for each model")
    print("  - Metrics summary table (printed above)")
    
    return all_metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate saved models and generate visualizations")
    parser.add_argument("--num_pairs", type=int, default=100000, help="Number of pairs for evaluation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    
    args = parser.parse_args()
    
    evaluate_saved_models(num_pairs=args.num_pairs, batch_size=args.batch_size)

