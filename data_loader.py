import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict
import random

class LegalClauseDataLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.clauses = []
        self.clause_types = []
        self.type_to_clauses = defaultdict(list)
        
    def load_all_clauses(self) -> Tuple[List[str], List[str]]:
        """Load all clauses from CSV files in the data directory."""
        clause_texts = []
        clause_labels = []
        
        csv_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        
        for csv_file in csv_files:
            file_path = os.path.join(self.data_dir, csv_file)
            try:
                df = pd.read_csv(file_path)
                if 'clause_text' in df.columns and 'clause_type' in df.columns:
                    for _, row in df.iterrows():
                        clause_text = str(row['clause_text']).strip()
                        clause_type = str(row['clause_type']).strip()
                        if clause_text and clause_text != 'nan':
                            clause_texts.append(clause_text)
                            clause_labels.append(clause_type)
                            self.type_to_clauses[clause_type].append(clause_text)
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")
                continue
        
        self.clauses = clause_texts
        self.clause_types = clause_labels
        
        print(f"Loaded {len(clause_texts)} clauses from {len(csv_files)} files")
        print(f"Found {len(self.type_to_clauses)} unique clause types")
        
        return clause_texts, clause_labels
    
    def generate_pairs(self, num_pairs: int = None, balance: bool = True) -> Tuple[List[Tuple[str, str]], List[int]]:
        """
        Generate pairs of clauses with similarity labels.
        Similar (1): same clause type
        Different (0): different clause types
        """
        if not self.clauses:
            self.load_all_clauses()
        
        pairs = []
        labels = []
        
        if num_pairs is None:
            num_pairs = len(self.clauses) * 2
        
        similar_pairs_needed = num_pairs // 2 if balance else int(num_pairs * 0.5)
        different_pairs_needed = num_pairs - similar_pairs_needed
        
        similar_pairs_generated = 0
        different_pairs_generated = 0
        
        max_attempts = num_pairs * 10
        attempts = 0
        
        while (similar_pairs_generated < similar_pairs_needed or 
               different_pairs_generated < different_pairs_needed) and attempts < max_attempts:
            attempts += 1
            
            if similar_pairs_generated < similar_pairs_needed:
                clause_type = random.choice(list(self.type_to_clauses.keys()))
                clauses_of_type = self.type_to_clauses[clause_type]
                if len(clauses_of_type) >= 2:
                    clause1, clause2 = random.sample(clauses_of_type, 2)
                    pairs.append((clause1, clause2))
                    labels.append(1)
                    similar_pairs_generated += 1
            
            if different_pairs_generated < different_pairs_needed:
                type1, type2 = random.sample(list(self.type_to_clauses.keys()), 2)
                clause1 = random.choice(self.type_to_clauses[type1])
                clause2 = random.choice(self.type_to_clauses[type2])
                pairs.append((clause1, clause2))
                labels.append(0)
                different_pairs_generated += 1
        
        print(f"Generated {len(pairs)} pairs: {similar_pairs_generated} similar, {different_pairs_generated} different")
        
        combined = list(zip(pairs, labels))
        random.shuffle(combined)
        pairs, labels = zip(*combined)
        
        return list(pairs), list(labels)
    
    def get_statistics(self) -> Dict:
        """Get statistics about the dataset."""
        if not self.clauses:
            self.load_all_clauses()
        
        stats = {
            'total_clauses': len(self.clauses),
            'unique_types': len(self.type_to_clauses),
            'type_distribution': {k: len(v) for k, v in self.type_to_clauses.items()}
        }
        
        return stats

