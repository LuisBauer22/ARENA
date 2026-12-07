"""Script to visualize the ResNet-based AR encoder architecture with classification head."""

from graphviz import Digraph
import os


def create_architecture_diagram(output_dir: str = ".", output_name: str = "ar_encoder_architecture"):
    """Create a visual diagram of the ResNet encoder + MLP auxiliary + classification head architecture.
    
    Args:
        output_dir: Directory to save the diagram
        output_name: Name of the output file (without extension)
    """
    
    dot = Digraph(comment='AR Encoder Architecture', format='png')
    dot.attr(rankdir='LR', size='16,10')
    dot.attr('graph', ranksep='1.5')
    dot.attr('graph', fontname='Arial', fontsize='12')
    
    # Input layers
    dot.node('resnet_output', 'ResNet-18 Backbone\nOutput: (B, 512)', fillcolor='lightblue')
    dot.node('input_aux', 'Auxiliary Input\n(B, aux_dim)', fillcolor='lightgreen')
    
    # Auxiliary MLP
    dot.node('aux_linear1', 'Linear\n(aux_dim → 32)', fillcolor='#FFB6C1')
    dot.node('aux_linear2', 'Linear\n(32 → 32)', fillcolor='#FFB6C1')
    dot.node('aux_embed', 'Auxiliary Embedding\n(B, 32)', fillcolor='#FFB6C1')
    
    # Concatenation
    dot.node('concat', 'Concatenate\n(B, 512+32=544)', fillcolor='#FFD700', shape='diamond')
    
    # Classification head (2 layers)
    dot.node('head_linear1', 'Linear\n(544 → 256)', fillcolor='#DDA0DD')
    #dot.node('head_relu', 'ReLU', fillcolor='#DDA0DD')
    dot.node('head_linear2', 'Linear\n(256 → 1)\nBinary Classification', fillcolor='#DDA0DD')
    
    dot.node('output', 'Output\n(B, 1)', fillcolor='#90EE90')
    
    # ResNet backbone connections
    dot.edge('resnet_output', 'concat')
    
    # Auxiliary MLP connections
    dot.edge('input_aux', 'aux_linear1')
    dot.edge('aux_linear1', 'aux_linear2')
    dot.edge('aux_linear2', 'aux_embed')
    
    # Concatenation
    dot.edge('resnet_output', 'concat')
    dot.edge('aux_embed', 'concat')
    
    # Classification head
    dot.edge('concat', 'head_linear1')
    dot.edge('head_linear1', 'head_relu')
    dot.edge('head_relu', 'head_linear2')
    dot.edge('head_linear2', 'output')
    
    # Add legend
    dot.attr('graph', label='ResNet-18 AARP Encoder Architecture\n' + 
             'ResNet embedding: 512D | + Auxiliary MLP: 32D → Total: 544D | Classification Head: 2 layers',
             labelloc='top', fontsize='11')
    
    # Save diagram
    output_path = os.path.join(output_dir, output_name)
    dot.render(output_path, cleanup=True)
    print(f"Architecture diagram saved to: {output_path}.png")


if __name__ == "__main__":
    create_architecture_diagram()
