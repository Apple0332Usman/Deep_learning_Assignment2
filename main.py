import numpy as np
import os
import json
import argparse
from sklearn.model_selection import train_test_split
import torch
from data_loader import LegalClauseDataLoader
from preprocessing import TextPreprocessor
from models import BiLSTMSimilarityModel, AttentionEncoderSimilarityModel
from trainer import ModelTrainer
from evaluator import ModelEvaluator
from visualizer import TrainingVisualizer
from gpu_config import print_gpu_info, get_device

class LegalClauseSimilarityPipeline:
    def __init__(self, data_dir: str = "data", results_dir: str = "results"):
        self.data_dir = data_dir
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        
        print_gpu_info()
        self.device = get_device()
        self.gpu_available = torch.cuda.is_available()
        
        if self.gpu_available:
            print("[OK] Training will use GPU acceleration")
        else:
            print("[!] Training will use CPU (slower)")
        
        self.data_loader = LegalClauseDataLoader(data_dir)
        self.preprocessor = None
        self.models = {}
        self.trainers = {}
        self.results = {}
        
    def load_and_preprocess_data(self, num_pairs: int = 50000, test_size: float = 0.2, 
                                  val_size: float = 0.1, random_state: int = 42):
        """Load data and create train/val/test splits."""
        print("=" * 60)
        print("Loading and preprocessing data...")
        print("=" * 60)
        
        pairs, labels = self.data_loader.generate_pairs(num_pairs=num_pairs, balance=True)
        
        all_texts = []
        for text1, text2 in pairs:
            all_texts.extend([text1, text2])
        
        self.preprocessor = TextPreprocessor(max_length=512, vocab_size=10000)
        self.preprocessor.build_vocab(all_texts)
        
        X1, X2 = self.preprocessor.preprocess_pairs(pairs)
        y = np.array(labels, dtype=np.float32)
        
        indices = np.arange(len(pairs))
        train_indices, temp_indices, y_train, y_temp = train_test_split(
            indices, y, test_size=(test_size + val_size), random_state=random_state
        )
        
        val_split = val_size / (test_size + val_size)
        val_indices, test_indices, y_val, y_test = train_test_split(
            temp_indices, y_temp, test_size=(1 - val_split), random_state=random_state
        )
        
        X1_train, X2_train = X1[train_indices], X2[train_indices]
        X1_val, X2_val = X1[val_indices], X2[val_indices]
        X1_test, X2_test = X1[test_indices], X2[test_indices]
        
        test_pairs = [pairs[i] for i in test_indices]
        
        print(f"Training set: {len(y_train)} pairs")
        print(f"Validation set: {len(y_val)} pairs")
        print(f"Test set: {len(y_test)} pairs")
        print(f"Vocabulary size: {self.preprocessor.get_vocab_size()}")
        
        return {
            'train': ((X1_train, X2_train), y_train),
            'val': ((X1_val, X2_val), y_val),
            'test': ((X1_test, X2_test), y_test),
            'test_pairs': test_pairs
        }
    
    def train_model(self, model_name: str, model_class, model_params: dict,
                   data_splits: dict, epochs: int = 20, batch_size: int = 32,
                   learning_rate: float = 0.001, weight_decay: float = 1e-3,
                   label_smoothing: float = 0.1):
        """Train a model."""
        print("=" * 60)
        print(f"Training {model_name}...")
        print("=" * 60)
        
        try:
            vocab_size = self.preprocessor.get_vocab_size()
            print(f"Building {model_name} model...")
            model = model_class(vocab_size=vocab_size, **model_params)
            
            total_params = sum(p.numel() for p in model.parameters())
            print(f"Model built successfully. Total parameters: {total_params:,}")
            
            trainer = ModelTrainer(model, model_name, self.device, save_dir=os.path.join(self.results_dir, "models"))
            
            X_train, y_train = data_splits['train']
            X_val, y_val = data_splits['val']
            
            print(f"Starting training with batch size {batch_size}...")
            training_info = trainer.train(
                X_train, y_train, X_val, y_val,
                epochs=epochs, batch_size=batch_size,
                learning_rate=learning_rate, weight_decay=weight_decay,
                label_smoothing=label_smoothing
            )
            
            self.models[model_name] = model
            self.trainers[model_name] = trainer
            
            print(f"\n{model_name} training completed!")
            print(f"Training time: {training_info['training_time']:.2f} seconds")
            
            return training_info
        except Exception as e:
            print(f"\n[X] Error training {model_name}:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def evaluate_model(self, model_name: str, data_splits: dict):
        """Evaluate a model."""
        print("=" * 60)
        print(f"Evaluating {model_name}...")
        print("=" * 60)
        
        trainer = self.trainers[model_name]
        X_test, y_test = data_splits['test']
        
        y_pred_proba = trainer.predict(X_test)
        
        evaluator = ModelEvaluator(y_test, y_pred_proba)
        metrics = evaluator.calculate_all_metrics()
        
        print(evaluator.get_metrics_summary())
        
        examples = evaluator.find_examples(
            data_splits['test_pairs'], 
            num_examples=5
        )
        
        self.results[model_name] = {
            'metrics': metrics,
            'examples': examples,
            'predictions': y_pred_proba.tolist(),
            'true_labels': y_test.tolist()
        }
        
        return metrics, examples
    
    def run_experiments(self, num_pairs: int = 50000, epochs: int = 20, 
                       batch_size: int = 32):
        """Run all experiments."""
        data_splits = self.load_and_preprocess_data(num_pairs=num_pairs)
        
        model_configs = {
            'BiLSTM': {
                'class': BiLSTMSimilarityModel,
                'params': {
                    'embedding_dim': 128,
                    'lstm_units': 128,
                    'max_length': 512,
                    'dropout_rate': 0.3
                }
            },
            'Attention Encoder': {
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
        
        histories = {}
        
        for model_name, config in model_configs.items():
            weight_decay = 1e-3 if 'Attention' in model_name else 1e-4
            label_smoothing = 0.1 if 'Attention' in model_name else 0.0
            training_info = self.train_model(
                model_name, config['class'], config['params'],
                data_splits, epochs=epochs, batch_size=batch_size,
                weight_decay=weight_decay, label_smoothing=label_smoothing
            )
            histories[model_name] = training_info['history']
            
            metrics, examples = self.evaluate_model(model_name, data_splits)
        
        visualizer = TrainingVisualizer(self.results_dir)
        
        for model_name, history in histories.items():
            visualizer.plot_training_history(history, model_name)
        
        metrics_dict = {name: self.results[name]['metrics'] 
                       for name in model_configs.keys()}
        visualizer.plot_metrics_comparison(metrics_dict)
        
        for metric in ['val_accuracy', 'val_loss']:
            visualizer.plot_comparison(histories, metric=metric)
        
        self.save_results(histories, metrics_dict)
        
        return histories, metrics_dict
    
    def evaluate_only(self, model_name: str, checkpoint_path: str,
                      num_pairs: int = 50000, batch_size: int = 32):
        """Load a saved model and evaluate only."""
        print("=" * 60)
        print(f"Evaluate only - {model_name}")
        print("=" * 60)
        
        data_splits = self.load_and_preprocess_data(num_pairs=num_pairs)
        
        # Match the same configs used in training
        model_configs = {
            'BiLSTM': {
                'class': BiLSTMSimilarityModel,
                'params': {
                    'embedding_dim': 128,
                    'lstm_units': 128,
                    'max_length': 512,
                    'dropout_rate': 0.3
                }
            },
            'Attention Encoder': {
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
        
        if model_name not in model_configs:
            raise ValueError("Unknown model_name. Use 'BiLSTM' or 'Attention Encoder'.")
        
        vocab_size = self.preprocessor.get_vocab_size()
        model = model_configs[model_name]['class'](vocab_size=vocab_size, **model_configs[model_name]['params'])
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] Loaded checkpoint: {checkpoint_path}")
        
        trainer = ModelTrainer(model, model_name, self.device, save_dir=os.path.join(self.results_dir, "models"))
        
        X_test, y_test = data_splits['test']
        y_pred_proba = trainer.predict(X_test)
        
        evaluator = ModelEvaluator(y_test, y_pred_proba)
        metrics = evaluator.calculate_all_metrics()
        print(evaluator.get_metrics_summary())
        
        examples = evaluator.find_examples(
            data_splits['test_pairs'],
            num_examples=5
        )
        
        self.results[model_name] = {
            'metrics': metrics,
            'examples': examples,
            'predictions': y_pred_proba.tolist(),
            'true_labels': y_test.tolist()
        }
        
        # Save summary just for this model
        self.save_results({model_name: {}}, {model_name: metrics})
        return metrics
    
    def save_results(self, histories: dict, metrics_dict: dict):
        """Save results to files."""
        results_summary = {
            'histories': histories,
            'metrics': metrics_dict,
            'examples': {name: self.results[name]['examples'] 
                        for name in self.results.keys()}
        }
        
        with open(f"{self.results_dir}/results_summary.json", 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        print(f"\nResults saved to {self.results_dir}/results_summary.json")
    
    def print_qualitative_examples(self, model_name: str, num_examples: int = 3):
        """Print qualitative examples."""
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        examples = self.results[model_name]['examples']
        
        print("=" * 60)
        print(f"Qualitative Examples for {model_name}")
        print("=" * 60)
        
        print("\n[OK] Correctly Classified Similar Pairs:")
        for i, ex in enumerate(examples['correct_similar'][:num_examples], 1):
            print(f"\nExample {i} (Probability: {ex['pred_proba']:.4f}):")
            print(f"Clause 1: {ex['pair'][0][:200]}...")
            print(f"Clause 2: {ex['pair'][1][:200]}...")
        
        print("\n[OK] Correctly Classified Different Pairs:")
        for i, ex in enumerate(examples['correct_different'][:num_examples], 1):
            print(f"\nExample {i} (Probability: {ex['pred_proba']:.4f}):")
            print(f"Clause 1: {ex['pair'][0][:200]}...")
            print(f"Clause 2: {ex['pair'][1][:200]}...")
        
        print("\n[X] Incorrectly Classified (Should be Similar):")
        for i, ex in enumerate(examples['incorrect_similar'][:num_examples], 1):
            print(f"\nExample {i} (Probability: {ex['pred_proba']:.4f}):")
            print(f"Clause 1: {ex['pair'][0][:200]}...")
            print(f"Clause 2: {ex['pair'][1][:200]}...")
        
        print("\n[X] Incorrectly Classified (Should be Different):")
        for i, ex in enumerate(examples['incorrect_different'][:num_examples], 1):
            print(f"\nExample {i} (Probability: {ex['pred_proba']:.4f}):")
            print(f"Clause 1: {ex['pair'][0][:200]}...")
            print(f"Clause 2: {ex['pair'][1][:200]}...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Legal Clause Similarity - Train/Evaluate")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--model", choices=["bilstm", "attention", "both"], default="both")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to saved model (.pt) for eval mode")
    parser.add_argument("--num_pairs", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=0, help="0 uses 64 if GPU else 32")
    args = parser.parse_args()
    
    pipeline = LegalClauseSimilarityPipeline()
    batch_size = (64 if pipeline.gpu_available else 32) if args.batch_size == 0 else args.batch_size
    
    if args.mode == "train":
        print("\n" + "=" * 60)
        print("Training Mode")
        print("=" * 60 + "\n")
        
        if args.model == "both":
            histories, metrics = pipeline.run_experiments(
                num_pairs=args.num_pairs,
                epochs=args.epochs,
                batch_size=batch_size
            )
        else:
            # Train a single selected model
            splits = pipeline.load_and_preprocess_data(num_pairs=args.num_pairs)
            configs = {
                "bilstm": ('BiLSTM', BiLSTMSimilarityModel, {
                    'embedding_dim': 128, 'lstm_units': 128, 'max_length': 512, 'dropout_rate': 0.3
                }),
                "attention": ('Attention Encoder', AttentionEncoderSimilarityModel, {
                    'embedding_dim': 128, 'encoder_units': 128, 'num_heads': 8,
                    'max_length': 512, 'dropout_rate': 0.5, 'num_layers': 1
                })
            }
            name, cls, params = configs[args.model]
            pipeline.train_model(name, cls, params, splits, epochs=args.epochs, batch_size=batch_size)
            pipeline.evaluate_model(name, splits)
    else:
        print("\n" + "=" * 60)
        print("Evaluation Mode")
        print("=" * 60 + "\n")
        
        if not args.checkpoint:
            raise SystemExit("Please provide --checkpoint path to a saved .pt model.")
        
        name_map = {"bilstm": "BiLSTM", "attention": "Attention Encoder"}
        if args.model not in name_map:
            raise SystemExit("For --mode eval, --model must be 'bilstm' or 'attention'.")
        
        pipeline.evaluate_only(
            model_name=name_map[args.model],
            checkpoint_path=args.checkpoint,
            num_pairs=args.num_pairs,
            batch_size=batch_size
        )
