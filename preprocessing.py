import re
import string
from typing import List, Tuple
import numpy as np
from collections import Counter

class TextPreprocessor:
    def __init__(self, max_length: int = 512, vocab_size: int = 10000):
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_built = False
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Simple word tokenization."""
        text = self.clean_text(text)
        tokens = text.split()
        return tokens
    
    def build_vocab(self, texts: List[str]):
        """Build vocabulary from texts."""
        word_counts = Counter()
        
        for text in texts:
            tokens = self.tokenize(text)
            word_counts.update(tokens)
        
        most_common = word_counts.most_common(self.vocab_size - 2)
        
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
        
        for idx, (word, count) in enumerate(most_common, start=2):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
        
        self.vocab_built = True
        print(f"Built vocabulary with {len(self.word_to_idx)} words")
    
    def text_to_sequence(self, text: str) -> List[int]:
        """Convert text to sequence of indices."""
        if not self.vocab_built:
            raise ValueError("Vocabulary not built. Call build_vocab first.")
        
        tokens = self.tokenize(text)
        sequence = [self.word_to_idx.get(token, 1) for token in tokens]
        return sequence
    
    def pad_sequence(self, sequence: List[int]) -> List[int]:
        """Pad or truncate sequence to max_length."""
        if len(sequence) > self.max_length:
            return sequence[:self.max_length]
        else:
            return sequence + [0] * (self.max_length - len(sequence))
    
    def preprocess_text(self, text: str) -> np.ndarray:
        """Preprocess a single text into padded sequence."""
        sequence = self.text_to_sequence(text)
        padded = self.pad_sequence(sequence)
        return np.array(padded, dtype=np.int32)
    
    def preprocess_pairs(self, pairs: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess pairs of texts."""
        sequences1 = []
        sequences2 = []
        
        for text1, text2 in pairs:
            seq1 = self.preprocess_text(text1)
            seq2 = self.preprocess_text(text2)
            sequences1.append(seq1)
            sequences2.append(seq2)
        
        return np.array(sequences1), np.array(sequences2)
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.word_to_idx) if self.vocab_built else 0

