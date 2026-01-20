"""
Visualization module for MFS compression in Transformer architectures
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict

class MFSVisualizer:
    """Visualizes MFS compression within Transformer architecture"""
    
    def __init__(self, mfs_components: List[str], num_layers: int = 12, num_heads: int = 12):
        self.mfs_components = set(mfs_components)
        self.num_layers = num_layers
        self.num_heads = num_heads
        
    def draw_transformer_with_mfs(self, save_path: str = None):
        """
        Draw Transformer architecture with MFS components highlighted
        - Green: Critical components (in MFS)
        - Yellow: Supporting components (moderate compression)
        - Red: Redundant components (aggressive compression)
        """
        fig, ax = plt.subplots(figsize=(15, 10))
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 12)
        ax.axis('off')
        
        # Draw layers
        layer_height = 0.8
        layer_spacing = 1.0
        
        for layer_idx in range(self.num_layers):
            y_pos = layer_idx * layer_spacing
            
            # Draw layer rectangle
            layer_rect = patches.Rectangle((1, y_pos), 13, layer_height, 
                                         linewidth=2, edgecolor='black', facecolor='lightblue', alpha=0.3)
            ax.add_patch(layer_rect)
            ax.text(0.5, y_pos + layer_height/2, f'Layer {layer_idx}', 
                   ha='center', va='center', fontsize=10, fontweight='bold')
            
            # Draw attention heads
            head_width = 0.6
            head_spacing = 0.7
            for head_idx in range(self.num_heads):
                x_pos = 2 + head_idx * head_spacing
                component_id = f'attn_L{layer_idx}_H{head_idx}'
                
                if component_id in self.mfs_components:
                    color = 'green'  # Critical
                    alpha = 0.8
                elif head_idx % 3 == 0:  # Example: some as supporting
                    color = 'yellow'
                    alpha = 0.6
                else:
                    color = 'red'  # Redundant
                    alpha = 0.4
                
                head_rect = patches.Rectangle((x_pos, y_pos + 0.1), head_width, layer_height - 0.2,
                                            linewidth=1, edgecolor='black', facecolor=color, alpha=alpha)
                ax.add_patch(head_rect)
                
                # Label every 3rd head
                if head_idx % 3 == 0:
                    ax.text(x_pos + head_width/2, y_pos + layer_height/2, f'H{head_idx}', 
                           ha='center', va='center', fontsize=8)
            
            # Draw FFN
            ffn_id = f'ffn_L{layer_idx}'
            if ffn_id in self.mfs_components:
                ffn_color = 'green'
                ffn_alpha = 0.8
            else:
                ffn_color = 'red'
                ffn_alpha = 0.4
            
            ffn_rect = patches.Rectangle((10, y_pos + 0.1), 3, layer_height - 0.2,
                                       linewidth=1, edgecolor='black', facecolor=ffn_color, alpha=ffn_alpha)
            ax.add_patch(ffn_rect)
            ax.text(11.5, y_pos + layer_height/2, 'FFN', ha='center', va='center', fontsize=10)
        
        # Add legend
        legend_elements = [
            patches.Patch(facecolor='green', alpha=0.8, label='Critical (MFS)'),
            patches.Patch(facecolor='yellow', alpha=0.6, label='Supporting'),
            patches.Patch(facecolor='red', alpha=0.4, label='Redundant')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        # Add title
        ax.set_title('Transformer Architecture with MFS Compression\n'
                    'Green: Preserved Components, Yellow/Red: Compressed/Removed', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def draw_compression_pipeline(self, save_path: str = None):
        """
        Draw the MFS compression pipeline diagram
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 8)
        ax.axis('off')
        
        # Pipeline steps
        steps = [
            ('Input Model', 1, 6),
            ('Component\nEnumeration', 3, 6),
            ('FCS\nCalculation', 5, 6),
            ('MFS\nIdentification', 7, 6),
            ('Differential\nCompression', 9, 6),
            ('Compressed\nModel', 11, 6)
        ]
        
        # Draw arrows and boxes
        for i, (label, x, y) in enumerate(steps):
            # Box
            rect = patches.Rectangle((x-0.8, y-0.5), 1.6, 1, 
                                   linewidth=2, edgecolor='black', facecolor='lightcoral', alpha=0.7)
            ax.add_patch(rect)
            ax.text(x, y, label, ha='center', va='center', fontsize=10, fontweight='bold')
            
            # Arrow to next step
            if i < len(steps) - 1:
                next_x = steps[i+1][1]
                arrow = patches.FancyArrowPatch((x + 0.8, y), (next_x - 0.8, y), 
                                               arrowstyle='->', mutation_scale=15, color='black')
                ax.add_patch(arrow)
        
        # Add title
        ax.set_title('MFS Compression Pipeline', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

# Example usage
if __name__ == "__main__":
    # Example MFS components
    mfs_components = ['attn_L0_H0', 'attn_L1_H1', 'ffn_L2']
    
    visualizer = MFSVisualizer(mfs_components)
    
    # Draw transformer with MFS
    visualizer.draw_transformer_with_mfs(save_path='transformer_mfs.png')
    
    # Draw compression pipeline
    visualizer.draw_compression_pipeline(save_path='compression_pipeline.png')