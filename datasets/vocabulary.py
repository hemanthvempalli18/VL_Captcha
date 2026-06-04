"""
datasets/vocabulary.py
Implements mapping utilities for alphanumeric and numeric CAPTCHA configurations,
handling the mandatory Connectionist Temporal Classification (CTC) blank token.
"""

from typing import List, Dict, Union
import torch

class Vocabulary:
    """
    Manages bidirectional mappings between character strings and integer sequences.
    
    Attributes:
        blank_token (int): Reserved index for the CTC blank token (always 0).
        alphabet (str): The active character set.
        char_to_idx (Dict[str, int]): Mapping from character to tensor index.
        idx_to_char (Dict[int, str]): Mapping from tensor index to character.
    """
    
    NUMERIC: str = "0123456789"
    ALPHANUMERIC: str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __init__(self, mode: str = "alphanumeric"):
        """
        Initializes the vocabulary based on the selected mode.
        
        Args:
            mode (str): 'numeric' for 10-class or 'alphanumeric' for 62-class.
        """
        self.mode: str = mode.lower()
        if self.mode == "numeric":
            self.alphabet = self.NUMERIC
        elif self.mode == "alphanumeric":
            self.alphabet = self.ALPHANUMERIC
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'numeric' or 'alphanumeric'.")

        self.blank_token: int = 0
        
        # 1-based indexing for characters to reserve 0 for CTC blank
        self.char_to_idx: Dict[str, int] = {char: idx + 1 for idx, char in enumerate(self.alphabet)}
        self.idx_to_char: Dict[int, str] = {idx + 1: char for idx, char in enumerate(self.alphabet)}
        self.idx_to_char[self.blank_token] = "<BLANK>"

    def __len__(self) -> int:
        """Returns total vocabulary size including the blank token."""
        return len(self.alphabet) + 1

    def encode(self, text: str) -> List[int]:
        """
        Converts a string into a list of integer indices.
        
        Args:
            text (str): The ground truth CAPTCHA string.
            
        Returns:
            List[int]: The encoded integer sequence.
        """
        return [self.char_to_idx[char] for char in text]

    def decode(self, indices: Union[List[int], 'torch.Tensor'], remove_blank: bool = True) -> str:
        """
        Converts a sequence of integers back to a string.
        
        Args:
            indices (List[int] or torch.Tensor): The predicted integer sequence.
            remove_blank (bool): If True, filters out the CTC blank token.
            
        Returns:
            str: The decoded string.
        """
        if hasattr(indices, "tolist"):
            indices = indices.tolist()
            
        chars = []
        for idx in indices:
            if remove_blank and idx == self.blank_token:
                continue
            chars.append(self.idx_to_char.get(idx, ""))
            
        return "".join(chars)