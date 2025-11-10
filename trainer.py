import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple
import time

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
    print("CUDA device count:", torch.cuda.device_count())

class ClausePairDataset(Dataset):
    def __init__(self, X1, X2, y):
        self.X1 = torch.LongTensor(X1)
        self.X2 = torch.LongTensor(X2)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X1[idx], self.X2[idx], self.y[idx]

class ModelTrainer:
    def __init__(self, model: nn.Module, model_name: str, device: torch.device, save_dir: str = "results/models"):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.save_dir = save_dir
        self.history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
        self.best_val_loss = float('inf')
        self.best_model_state = None
        os.makedirs(self.save_dir, exist_ok=True)
        
    def train(self, X_train: Tuple[np.ndarray, np.ndarray], y_train: np.ndarray,
              X_val: Tuple[np.ndarray, np.ndarray], y_val: np.ndarray,
              epochs: int = 20, batch_size: int = 32,
              learning_rate: float = 0.001, weight_decay: float = 1e-3,
              label_smoothing: float = 0.1) -> Dict:
        """Train the model."""
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                         factor=0.5, patience=3, min_lr=1e-7)
        
        train_dataset = ClausePairDataset(X_train[0], X_train[1], y_train)
        val_dataset = ClausePairDataset(X_val[0], X_val[1], y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        start_time = time.time()
        patience = 5
        patience_counter = 0
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for X1_batch, X2_batch, y_batch in train_loader:
                X1_batch = X1_batch.to(self.device)
                X2_batch = X2_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                # Apply label smoothing
                if label_smoothing > 0:
                    y_batch_smooth = y_batch * (1 - label_smoothing) + 0.5 * label_smoothing
                else:
                    y_batch_smooth = y_batch
                
                optimizer.zero_grad()
                outputs = self.model(X1_batch, X2_batch).squeeze()
                loss = criterion(outputs, y_batch_smooth)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                train_correct += (preds == y_batch).sum().item()
                train_total += y_batch.size(0)
            
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for X1_batch, X2_batch, y_batch in val_loader:
                    X1_batch = X1_batch.to(self.device)
                    X2_batch = X2_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    
                    outputs = self.model(X1_batch, X2_batch).squeeze()
                    loss = criterion(outputs, y_batch)
                    
                    val_loss += loss.item()
                    probs = torch.sigmoid(outputs)
                    preds = (probs > 0.5).float()
                    val_correct += (preds == y_batch).sum().item()
                    val_total += y_batch.size(0)
            
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total
            
            self.history['loss'].append(avg_train_loss)
            self.history['val_loss'].append(avg_val_loss)
            self.history['accuracy'].append(train_acc)
            self.history['val_accuracy'].append(val_acc)
            
            scheduler.step(avg_val_loss)
            
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self.best_model_state = self.model.state_dict().copy()
                patience_counter = 0
                # Save checkpoint whenever a new best model is found
                self._save_checkpoint(is_best=True)
            else:
                patience_counter += 1
            
            print(f'Epoch {epoch+1}/{epochs} - Loss: {avg_train_loss:.4f}, Acc: {train_acc:.4f}, '
                  f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}')
            
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break
        
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
            # Save the final best model at the end of training
            self._save_checkpoint(is_best=True, final=True)
        
        training_time = time.time() - start_time
        
        return {
            'history': self.history,
            'training_time': training_time
        }
    
    def predict(self, X: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Make predictions."""
        self.model.eval()
        dataset = ClausePairDataset(X[0], X[1], np.zeros(len(X[0])))
        loader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        predictions = []
        with torch.no_grad():
            for X1_batch, X2_batch, _ in loader:
                X1_batch = X1_batch.to(self.device)
                X2_batch = X2_batch.to(self.device)
                outputs = self.model(X1_batch, X2_batch).squeeze()
                probs = torch.sigmoid(outputs)
                # Handle both batched and single predictions
                if probs.dim() == 0:
                    predictions.append(probs.cpu().numpy())
                else:
                    predictions.extend(probs.cpu().numpy())
        
        return np.array(predictions)
    
    def get_model_summary(self) -> str:
        """Get model summary as string."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return f"Total parameters: {total_params:,}\nTrainable parameters: {trainable_params:,}"

    def _save_checkpoint(self, is_best: bool = False, final: bool = False):
        """Save model checkpoint/state dict."""
        safe_name = self.model_name.lower().replace(' ', '_')
        filename = f"{safe_name}_best.pt" if is_best else f"{safe_name}_last.pt"
        if final and is_best:
            filename = f"{safe_name}_best_final.pt"
        path = os.path.join(self.save_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'history': self.history,
            'best_val_loss': self.best_val_loss,
        }, path)
        print(f"[OK] Saved model checkpoint to {path}")
