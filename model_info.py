import json
from models import BiLSTMSimilarityModel, AttentionEncoderSimilarityModel

def get_model_architecture_info(vocab_size: int = 10000):
    """Generate detailed architecture information for both models."""
    
    bilstm_model = BiLSTMSimilarityModel(
        vocab_size=vocab_size,
        embedding_dim=128,
        lstm_units=128,
        max_length=512,
        dropout_rate=0.3
    )
    bilstm_model.build_model()
    
    attention_model = AttentionEncoderSimilarityModel(
        vocab_size=vocab_size,
        embedding_dim=128,
        encoder_units=128,
        num_heads=4,
        max_length=512,
        dropout_rate=0.3
    )
    attention_model.build_model()
    
    bilstm_params = bilstm_model.model.count_params()
    attention_params = attention_model.model.count_params()
    
    info = {
        'BiLSTM Model': {
            'architecture': 'Bidirectional LSTM with Siamese Network',
            'parameters': {
                'vocab_size': vocab_size,
                'embedding_dim': 128,
                'lstm_units': 128,
                'max_length': 512,
                'dropout_rate': 0.3
            },
            'total_parameters': bilstm_params,
            'layers': [
                'Embedding Layer (vocab_size x embedding_dim)',
                'Bidirectional LSTM (128 units each direction)',
                'Feature Combination (concatenate, subtract, multiply)',
                'Dense Layer (256 units, ReLU)',
                'Dropout (0.3)',
                'Dense Layer (128 units, ReLU)',
                'Dropout (0.3)',
                'Output Layer (1 unit, Sigmoid)'
            ],
            'rationale': 'BiLSTM captures sequential dependencies in both directions, '
                         'making it effective for understanding legal clause semantics. '
                         'The Siamese architecture allows comparison of clause pairs.'
        },
        'Attention Encoder Model': {
            'architecture': 'Multi-Head Attention Encoder with Siamese Network',
            'parameters': {
                'vocab_size': vocab_size,
                'embedding_dim': 128,
                'encoder_units': 128,
                'num_heads': 4,
                'max_length': 512,
                'dropout_rate': 0.3
            },
            'total_parameters': attention_params,
            'layers': [
                'Embedding Layer (vocab_size x embedding_dim)',
                'Multi-Head Attention (4 heads)',
                'Layer Normalization',
                'Feed-Forward Network (256 units)',
                'Layer Normalization',
                'Global Average Pooling',
                'Feature Combination (concatenate, subtract, multiply)',
                'Dense Layer (256 units, ReLU)',
                'Dropout (0.3)',
                'Dense Layer (128 units, ReLU)',
                'Dropout (0.3)',
                'Output Layer (1 unit, Sigmoid)'
            ],
            'rationale': 'Multi-head attention mechanism allows the model to focus on '
                         'different aspects of legal clauses simultaneously. The encoder '
                         'architecture captures long-range dependencies effectively.'
        }
    }
    
    return info

def print_model_info():
    """Print model architecture information."""
    info = get_model_architecture_info()
    
    for model_name, details in info.items():
        print("=" * 60)
        print(f"{model_name}")
        print("=" * 60)
        print(f"\nArchitecture: {details['architecture']}")
        print(f"\nTotal Parameters: {details['total_parameters']:,}")
        print(f"\nHyperparameters:")
        for key, value in details['parameters'].items():
            print(f"  {key}: {value}")
        print(f"\nLayer Structure:")
        for i, layer in enumerate(details['layers'], 1):
            print(f"  {i}. {layer}")
        print(f"\nRationale:")
        print(f"  {details['rationale']}")
        print()

if __name__ == "__main__":
    print_model_info()

