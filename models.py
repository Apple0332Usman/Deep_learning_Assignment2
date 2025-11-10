import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class BiLSTMSimilarityModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128, 
                 lstm_units: int = 128, max_length: int = 512, 
                 dropout_rate: float = 0.3):
        super(BiLSTMSimilarityModel, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.max_length = max_length
        self.dropout_rate = dropout_rate
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, lstm_units, batch_first=True, 
                           bidirectional=True, dropout=dropout_rate)
        
        combined_dim = lstm_units * 2 * 5
        self.fc1 = nn.Linear(combined_dim, 256)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.output = nn.Linear(128, 1)
        
    def forward(self, clause1, clause2):
        embedded1 = self.embedding(clause1)
        embedded2 = self.embedding(clause2)
        
        lstm_out1, (hidden1, cell1) = self.lstm(embedded1)
        lstm_out2, (hidden2, cell2) = self.lstm(embedded2)
        
        encoded1 = torch.cat([hidden1[-2], hidden1[-1]], dim=1)
        encoded2 = torch.cat([hidden2[-2], hidden2[-1]], dim=1)
        
        diff = encoded1 - encoded2
        abs_diff = torch.abs(diff)
        multiply = encoded1 * encoded2
        
        combined = torch.cat([encoded1, encoded2, diff, abs_diff, multiply], dim=1)
        
        x = F.relu(self.fc1(combined))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        logits = self.output(x)
        return logits

class AttentionEncoderSimilarityModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 encoder_units: int = 128, num_heads: int = 8,
                 max_length: int = 512, dropout_rate: float = 0.5, num_layers: int = 1):
        super(AttentionEncoderSimilarityModel, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.encoder_units = encoder_units
        self.num_heads = num_heads
        self.max_length = max_length
        self.dropout_rate = dropout_rate
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout_rate)
        # Learnable positional embeddings (+1 for CLS token)
        self.positional_embeddings = nn.Parameter(torch.zeros(1, max_length + 1, embedding_dim))
        nn.init.trunc_normal_(self.positional_embeddings, std=0.02)
        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=encoder_units * 2,
            dropout=dropout_rate,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        combined_dim = embedding_dim * 5
        self.fc1 = nn.Linear(combined_dim, 256)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.output = nn.Linear(128, 1)
        
    def forward(self, clause1, clause2):
        # Embeddings + positional + CLS token
        bsz, seq_len = clause1.size(0), clause1.size(1)
        pos = self.positional_embeddings[:, :seq_len + 1, :]
        cls_tok = self.cls_token.expand(bsz, -1, -1)
        
        emb1 = self.embed_dropout(self.embedding(clause1))
        emb2 = self.embed_dropout(self.embedding(clause2))
        x1 = torch.cat([cls_tok, emb1], dim=1) + pos
        x2 = torch.cat([cls_tok, emb2], dim=1) + pos
        
        # Masks (pad tokens masked, CLS not masked)
        mask1 = torch.cat([torch.zeros(bsz, 1, dtype=torch.bool, device=clause1.device),
                           (clause1 == 0)], dim=1)
        mask2 = torch.cat([torch.zeros(bsz, 1, dtype=torch.bool, device=clause2.device),
                           (clause2 == 0)], dim=1)
        
        enc1 = self.transformer_encoder(x1, src_key_padding_mask=mask1)
        enc2 = self.transformer_encoder(x2, src_key_padding_mask=mask2)
        
        # Use CLS token representation
        pooled1 = enc1[:, 0, :]
        pooled2 = enc2[:, 0, :]
        
        diff = pooled1 - pooled2
        abs_diff = torch.abs(diff)
        multiply = pooled1 * pooled2
        
        combined = torch.cat([pooled1, pooled2, diff, abs_diff, multiply], dim=1)
        
        x = F.relu(self.fc1(combined))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        logits = self.output(x)
        return logits
