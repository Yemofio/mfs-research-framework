# Minimal Functional Subsets (MFS) Research Framework

A comprehensive framework for identifying and preserving reasoning-critical components in transformer architectures through systematic compression.

## Overview

This repository contains the implementation of Minimal Functional Subsets (MFS), a novel approach to transformer compression that identifies the smallest set of components necessary to maintain reasoning capabilities. The framework systematically evaluates component criticality through ablation studies and gradient-based analysis.

## Key Features

- **Component Ablation Framework**: Systematic evaluation of attention heads, feed-forward networks, and layer normalization
- **Functional Criticality Scoring (FCS)**: Quantitative measurement of component importance for reasoning tasks
- **Iterative MFS Identification**: Algorithm for finding minimal subsets that preserve performance within epsilon bounds
- **Three-Tier Differential Compression**: Intelligent compression strategy based on component criticality
- **Gradient-Based FCS Approximation**: 100x faster alternative to exhaustive ablation
- **Attention Pattern Analysis**: Visualization and classification of critical attention mechanisms
- **Comprehensive Visualization Suite**: Interactive dashboards for analyzing results

## Repository Structure

```
├── data/
│   ├── logical_inference_full.csv          # Complete logical reasoning dataset
│   ├── logical_inference_train.json        # Training split
│   ├── logical_inference_validation.json   # Validation split
│   └── logical_inference_test.json         # Test split
├── scripts/
│   └── logical_inference_generator.py      # Dataset generation utilities
├── visualizations/
│   ├── mfs_overview_dashboard.html         # Interactive dataset overview
│   ├── mfs_performance_scatter.html        # Performance analysis
│   ├── mfs_reasoning_hierarchy.html        # Reasoning hierarchy visualization
│   ├── mfs_logical_forms.html              # Logical form distribution
│   ├── mfs_performance_analysis.png        # Static performance charts
│   └── mfs_component_criticality.png       # Component criticality analysis
├── mfs_visualization_dashboard.py          # Main visualization script
├── mfs_visualization_notebook.ipynb        # Interactive analysis notebook
├── requirements.txt                        # Python dependencies
├── .gitignore                             # Git ignore rules
└── README.md                              # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/mfs-research-framework.git
cd mfs-research-framework
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Dataset Analysis
```python
from mfs_visualization_dashboard import MFSVisualizer

# Load and analyze the logical inference dataset
visualizer = MFSVisualizer('data/logical_inference_full.csv')
visualizer.generate_mfs_report()

# Generate all visualizations
visualizer.create_overview_dashboard()
visualizer.create_reasoning_performance_plot()
```

### Run Visualizations
```bash
# Generate all visualization files
python mfs_visualization_dashboard.py

# Open interactive dashboards in your browser
# - mfs_overview_dashboard.html
# - mfs_reasoning_hierarchy.html
# - mfs_performance_scatter.html
# - mfs_logical_forms.html
```

### Interactive Analysis
Open `mfs_visualization_notebook.ipynb` in Jupyter Lab or VS Code for interactive exploration of the dataset and results.

## Dataset Description

The framework includes a comprehensive logical reasoning dataset with:

- **3,847 logical inference samples**
- **3 categories**: Propositional Logic, Syllogistic Reasoning, First-Order Logic
- **3 difficulty levels**: Easy, Medium, Hard
- **40 reasoning types** including Modus Ponens, Modus Tollens, Disjunctive Syllogism, etc.
- **Overall accuracy baseline**: 73.21%

### Category Performance
- **First-Order Logic**: 90.02% accuracy (992 samples)
- **Propositional Logic**: 87.21% accuracy (1,571 samples)
- **Syllogistic Reasoning**: 50.00% accuracy (1,284 samples)

### Difficulty Performance
- **Easy**: 93.51% accuracy (971 samples)
- **Medium**: 71.43% accuracy (1,386 samples)
- **Hard**: 67.58% accuracy (1,490 samples)

## MFS Algorithm Overview

### 1. Component Ablation
Systematically remove or zero-out model components (attention heads, FFN layers, etc.) and measure performance impact on reasoning tasks.

### 2. Functional Criticality Scoring
Calculate FCS(c) = |ΔP_R| / ΔC where:
- ΔP_R is the change in reasoning performance
- ΔC is the change in computational cost

### 3. Iterative MFS Identification
Greedy algorithm that finds the minimal set of components preserving performance within ε tolerance.

### 4. Three-Tier Compression
- **Tier 1 (Critical)**: 8-bit quantization only
- **Tier 2 (Supporting)**: 4-bit quantization + 50% pruning
- **Tier 3 (Redundant)**: 2-bit quantization or removal

## Usage Examples

### Basic MFS Analysis
```python
from mfs_research_code import MFSIdentifier, ReasoningEvaluator

# Initialize evaluator with reasoning tasks
tasks = ['arithmetic_reasoning', 'logical_reasoning']
evaluator = ReasoningEvaluator(tasks)

# Load your transformer model
model = YourTransformerModel()

# Run MFS identification
epsilon = 0.05  # Allow 5% performance degradation
mfs_identifier = MFSIdentifier(model, evaluator, epsilon=epsilon)
critical_components = mfs_identifier.identify_mfs(dataset)

# Export configuration
mfs_identifier.export_mfs('mfs_config.json')
```

### Gradient-Based FCS (Faster Alternative)
```python
from mfs_research_code import GradientBasedFCS

# Initialize gradient-based FCS calculator
gfcs = GradientBasedFCS(model, evaluator)

# Compute FCS scores (100x faster than ablation)
fcs_scores = gfcs.compute_gradient_fcs(dataset, num_steps=100)
```

### Attention Pattern Analysis
```python
from mfs_research_code import AttentionPatternAnalyzer

# Analyze attention patterns in critical heads
analyzer = AttentionPatternAnalyzer(model)
pattern = analyzer.extract_attention_patterns(input_ids, layer_idx=5, head_idx=3)
pattern_type = analyzer.classify_attention_pattern(pattern)

# Visualize attention heatmap
analyzer.visualize_attention_heatmap(pattern, tokens, 'attention_heatmap.png')
```

## Results and Visualizations

The repository includes comprehensive visualizations of:

1. **Dataset Overview**: Category distributions, difficulty levels, validity ratios
2. **Performance Analysis**: Accuracy by category, difficulty, and reasoning type
3. **Component Criticality**: FCS scores, layer-wise distributions, compression trade-offs
4. **Interactive Dashboards**: Sunburst charts, scatter plots, treemaps for deep exploration

## Citation

If you use this framework in your research, please cite:

```
@misc{yemofio2026minimal,
  title={Minimal Functional Subsets in Transformer Architectures: A Compression Framework for Preserving Emergent Reasoning},
  author={Digney Yemofio},
  year={2026},
  journal={AIRR},
  ID={2970078},
  Status={Under review}
}
```

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

Digney Yemofio - Research on transformer compression and reasoning preservation
digneyodoi@icloud.com

---

*This framework represents a significant advancement in understanding which components of transformer architectures are truly essential for reasoning capabilities, enabling more efficient and interpretable AI systems.*
