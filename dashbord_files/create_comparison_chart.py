"""
Create Model Comparison Chart
Generates a professional visualization comparing all 4 models
"""

import matplotlib.pyplot as plt
import numpy as np

# Your actual results
models = ['LSTM', 'Bi-LSTM', 'Attention-\nLSTM', 'GRU']
mae = [1.17, 1.25, 1.41, 1.51]
r2 = [0.996, 0.995, 0.995, 0.994]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# MAE comparison
colors = ['gold', 'silver', 'orange', 'lightblue']
bars1 = ax1.bar(models, mae, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('MAE (cases)', fontsize=12, fontweight='bold')
ax1.set_title('Mean Absolute Error by Model', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 2])
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# R² comparison
bars2 = ax2.bar(models, r2, color=colors, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('R² Score', fontsize=12, fontweight='bold')
ax2.set_title('Model Accuracy (R²)', fontsize=14, fontweight='bold')
ax2.set_ylim([0.990, 1.0])  # Adjusted to show differences better
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# Add a title for the whole figure
fig.suptitle('Disease Outbreak Prediction - Model Comparison', 
             fontsize=16, fontweight='bold', y=1.02)

plt.tight_layout()

# Save the figure
plt.savefig('my_model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Chart saved as 'my_model_comparison.png'")

# Also save to results folder if it exists
try:
    plt.savefig('results/my_model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Chart also saved to 'results/my_model_comparison.png'")
except:
    pass

plt.show()