/**
 * OpGraph - Passive computation graph structure.
 * 
 * This module defines the operation graph nodes that represent
 * the computation. OpNodes are passive - they just describe operations,
 * they don't execute them. The Evaluator is responsible for execution.
 * 
 * KEY PRINCIPLES:
 * - OpNodes are passive structure (no execution logic)
 * - No cached values (Evaluator manages caching)
 * - Only forward references (inputs)
 * - Polymorphic operations (each op is a subclass)
 */
module opgraph;

import backend;
import dshould;

/**
 * Base class for all operation nodes.
 * 
 * OpNodes describe operations but don't execute them.
 * The Evaluator calls forward/backward with pre-allocated buffers.
 */
abstract class OpNode
{
    OpNode[] inputs;  // Only forward references
    
    /**
     * Execute forward pass (mutating - writes to output).
     * 
     * Params:
     *   backend = Backend to use for computation
     *   output = Pre-allocated buffer to write result
     *   inputValues = Computed values from inputs
     * 
     * Note: Does NOT call backend.materialize() - just applies ops
     */
    abstract void forward(Backend backend, TensorView output, TensorView[] inputValues);
    
    /**
     * Compute gradients w.r.t. inputs (mutating - writes to gradInputs).
     * 
     * Params:
     *   backend = Backend to use for computation
     *   gradInputs = Pre-allocated output buffers (one per input)
     *   gradOutput = Gradient w.r.t. this node's output
     *   savedData = Saved values from forward (inputs or output, depending on op)
     * 
     * Note: Does NOT call backend.materialize() - just applies ops
     */
    abstract void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    );
    
    /**
     * Does this operation need to save its inputs for backward pass?
     */
    abstract bool needsSavedInputs();
    
    /**
     * Does this operation need to save its output for backward pass?
     */
    abstract bool needsSavedOutput();
}

/**
 * Parameter node - leaf node with trainable data.
 * 
 * Parameters have persistent data and gradient buffers.
 * They don't have inputs (they're leaf nodes).
 */
class ParameterNode : OpNode
{
    TensorView data;  // Persistent parameter buffer
    TensorView grad;  // Persistent gradient buffer
    
    this(TensorView data, TensorView grad)
    {
        this.data = data;
        this.grad = grad;
        this.inputs = [];  // Leaf node - no inputs
    }
    
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 0, "Parameter node has no inputs");
        backend.copy(output, data);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 0, "Parameter node has no inputs");
        // Gradient accumulates in this.grad (handled by Evaluator)
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return false; }
}

/**
 * Addition operation: output = a + b
 * 
 * Forward: output = a + b
 * Backward: grad_a = grad_output, grad_b = grad_output
 */
class AddNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Add requires 2 inputs");
        backend.add(output, inputValues[0], inputValues[1]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 2, "Add has 2 inputs");
        // d/da (a + b) = 1, d/db (a + b) = 1
        backend.copy(gradInputs[0], gradOutput);
        backend.copy(gradInputs[1], gradOutput);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return false; }
}

/**
 * Multiplication operation: output = a * b
 * 
 * Forward: output = a * b
 * Backward: grad_a = grad_output * b, grad_b = grad_output * a
 */
class MulNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Mul requires 2 inputs");
        backend.mul(output, inputValues[0], inputValues[1]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 2, "Mul has 2 inputs");
        assert(savedData.length == 2, "Mul needs saved inputs");
        
        // d/da (a * b) = b, d/db (a * b) = a
        // savedData = [a, b] (inputs)
        backend.mul(gradInputs[0], gradOutput, savedData[1]);  // grad_a = grad_out * b
        backend.mul(gradInputs[1], gradOutput, savedData[0]);  // grad_b = grad_out * a
    }
    
    override bool needsSavedInputs() { return true; }  // Need both inputs
    override bool needsSavedOutput() { return false; }
}

/**
 * Negation operation: output = -input
 * 
 * Forward: output = -input
 * Backward: grad_input = -grad_output
 */
class NegNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Neg requires 1 input");
        backend.neg(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Neg has 1 input");
        // d/dx (-x) = -1
        backend.neg(gradInputs[0], gradOutput);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return false; }
}

/**
 * Exponential operation: output = exp(input)
 * 
 * Forward: output = exp(input)
 * Backward: grad_input = grad_output * exp(input)
 */
class ExpNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Exp requires 1 input");
        backend.exp(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Exp has 1 input");
        assert(savedData.length == 1, "Exp needs saved output");
        
        // d/dx exp(x) = exp(x)
        // savedData = [exp(x)] (output)
        backend.mul(gradInputs[0], gradOutput, savedData[0]);  // grad_x = grad_out * exp(x)
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return true; }  // Need output exp(x)
}

/**
 * ReLU operation: output = max(0, input)
 * 
 * Forward: output = max(0, input)
 * Backward: grad_input = grad_output * (input > 0)
 */
class ReluNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Relu requires 1 input");
        backend.relu(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Relu has 1 input");
        assert(savedData.length == 1, "Relu needs saved input");
        
        // d/dx relu(x) = 1 if x > 0, else 0
        // We need to compute: grad_input = grad_output * (input > 0)
        // For now, we'll need a helper operation for this
        // TODO: Implement element-wise comparison and masking
        assert(false, "ReLU backward not fully implemented yet");
    }
    
    override bool needsSavedInputs() { return true; }  // Need input for comparison
    override bool needsSavedOutput() { return false; }
}

// Smoke test - detailed tests are in tests/test_opgraph_nodes.d
unittest
{
    import std.stdio;
    writeln("OpGraph module loaded successfully");
}
