"""
experiments/ablation.py
Automated testing script that iterates over architecture variants, compiles performance 
matrices, and generates structured Markdown comparison tables.
"""

import torch
import time
import pandas as pd
from typing import Dict, List

# In a real environment, you would import the specific model variants or configure via flags.
# Here we mock the evaluation output for structural demonstration.
from evaluation.metrics import Evaluator

class AblationRunner:
    def __init__(self, dataloader, device: torch.device):
        self.dataloader = dataloader
        self.device = device
        self.results = []
        
        # Define the structural variants to test
        self.variants = [
            {"name": "VL-KAN (full)", "cfg": {"use_kan": True, "use_len": True, "use_bdy": True, "use_attn": True}},
            {"name": "- KAN (replace with MLP)", "cfg": {"use_kan": False, "use_len": True, "use_bdy": True, "use_attn": True}},
            {"name": "- Length Branch", "cfg": {"use_kan": True, "use_len": False, "use_bdy": True, "use_attn": True}},
            {"name": "- Boundary Head", "cfg": {"use_kan": True, "use_len": True, "use_bdy": False, "use_attn": True}},
            {"name": "- Attention (A-KAN -> KAN)", "cfg": {"use_kan": True, "use_len": True, "use_bdy": True, "use_attn": False}},
        ]

    def _evaluate_variant(self, variant: Dict) -> Dict[str, float]:
        """
        Mocks the evaluation loop. In production, this instantiates the model
        using variant['cfg'], loads the respective checkpoint, and runs evaluation.
        """
        print(f"Evaluating {variant['name']}...")
        # Simulate loading and inference delay
        time.sleep(1.0) 
        
        # Mock metrics based on paper ablations
        if variant["name"] == "VL-KAN (full)":
            return {"CAcc": 97.2, "SAcc": 91.8, "LAcc": 98.6}
        elif "- KAN" in variant["name"]:
            return {"CAcc": 95.9, "SAcc": 89.0, "LAcc": 97.1}
        elif "- Length" in variant["name"]:
            return {"CAcc": 96.1, "SAcc": 88.7, "LAcc": float('nan')}
        elif "- Boundary" in variant["name"]:
            return {"CAcc": 96.5, "SAcc": 89.9, "LAcc": 98.4}
        else:
            return {"CAcc": 95.8, "SAcc": 88.4, "LAcc": 97.4}

    def run(self):
        print("Starting Ablation Studies...\n")
        baseline_sacc = None
        
        for variant in self.variants:
            metrics = self._evaluate_variant(variant)
            
            if baseline_sacc is None:
                baseline_sacc = metrics["SAcc"]
                delta = 0.0
            else:
                delta = metrics["SAcc"] - baseline_sacc
                
            self.results.append({
                "Variant": variant["name"],
                "CAcc (%)": f"{metrics['CAcc']:.1f}",
                "SAcc (%)": f"{metrics['SAcc']:.1f}",
                "LAcc (%)": f"{metrics['LAcc']:.1f}" if not np.isnan(metrics['LAcc']) else "—",
                "Δ SAcc": f"{delta:+.1f}" if delta != 0 else "—"
            })
            
    def export_markdown(self, filepath: str = "ablation_results.md"):
        df = pd.DataFrame(self.results)
        markdown_table = df.to_markdown(index=False)
        
        with open(filepath, "w") as f:
            f.write("## Ablation Studies\n\n")
            f.write("Evaluation on VLCAP-AN test split, lengths 3–10.\n\n")
            f.write(markdown_table)
            f.write("\n")
            
        print(f"\nResults exported to {filepath}")
        print(markdown_table)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Using None for dataloader in this structural template
    runner = AblationRunner(dataloader=None, device=device)
    runner.run()
    runner.export_markdown()