# StrideGNN

Companion code for *StrideGNN: Long-Range Graph Inference*. This minimal reference implementation covers spectral vertex ordering, Gray-code placement, sparse neighbor aggregation, and a block of learned XOR-addressed pair exchanges.

## Installation

Use Python 3.10 or newer. The reference implementation runs on CPU.

```sh
git clone https://github.com/HayesShi/VLDB-StrideGNN.git
cd VLDB-StrideGNN
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "from stridegnn import StrideGNN, compile_layout"
```

## Usage

Compile a reusable layout with `compile_layout(edge_index, num_nodes)`, then call `model(features, edge_index, layout)` on an instance of `StrideGNN`. Use a `torch.long` tensor of shape `(2, E)` for the source and destination vertex indices. For an undirected graph, supply both directions. Features have shape `(N, input_width)`. Set `max_nodes` to at least `N` and choose `width` so that each of the `heads` has an even number of features. Keep the model and input tensors on the same device. The output has one row per vertex in input order.

This companion implements the initial placement and a single reference inference block. The placement refinement and optimized executor are outside its scope.
