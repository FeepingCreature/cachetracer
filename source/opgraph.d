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
 * Subtraction operation: output = a - b
 * 
 * Forward: output = a - b
 * Backward: grad_a = grad_output, grad_b = -grad_output
 */
class SubNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Sub requires 2 inputs");
        backend.sub(output, inputValues[0], inputValues[1]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 2, "Sub has 2 inputs");
        // d/da (a - b) = 1, d/db (a - b) = -1
        backend.copy(gradInputs[0], gradOutput);
        backend.neg(gradInputs[1], gradOutput);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return false; }
}

/**
 * Division operation: output = a / b
 * 
 * Forward: output = a / b
 * Backward: grad_a = grad_output / b, grad_b = -grad_output * a / (b * b)
 */
class DivNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Div requires 2 inputs");
        backend.div(output, inputValues[0], inputValues[1]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 2, "Div has 2 inputs");
        assert(savedData.length == 2, "Div needs saved inputs");
        
        // d/da (a / b) = 1 / b
        // d/db (a / b) = -a / (b * b)
        // savedData = [a, b] (inputs)
        
        // grad_a = grad_output / b
        backend.div(gradInputs[0], gradOutput, savedData[1]);
        
        // grad_b = -grad_output * a / (b * b)
        // First compute b * b
        auto bSquaredBuffer = backend.allocate(savedData[1].totalSize() * savedData[1].elementSize);
        auto bSquared = TensorView(
            bSquaredBuffer,
            savedData[1].dims,
            savedData[1].strides,
            0,
            savedData[1].elementSize
        );
        backend.mul(bSquared, savedData[1], savedData[1]);
        
        // Then compute grad_output * a
        auto tempBuffer = backend.allocate(gradOutput.totalSize() * gradOutput.elementSize);
        auto temp = TensorView(
            tempBuffer,
            gradOutput.dims,
            gradOutput.strides,
            0,
            gradOutput.elementSize
        );
        backend.mul(temp, gradOutput, savedData[0]);
        
        // Then divide by b^2
        backend.div(gradInputs[1], temp, bSquared);
        
        // Finally negate
        backend.neg(gradInputs[1], gradInputs[1]);
        
        backend.free(bSquaredBuffer);
        backend.free(tempBuffer);
    }
    
    override bool needsSavedInputs() { return true; }  // Need both a and b
    override bool needsSavedOutput() { return false; }
}

/**
 * Logarithm operation: output = log(input)
 * 
 * Forward: output = log(input)
 * Backward: grad_input = grad_output / input
 */
class LogNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Log requires 1 input");
        backend.log(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Log has 1 input");
        assert(savedData.length == 1, "Log needs saved input");
        
        // d/dx log(x) = 1/x
        // savedData = [x] (input)
        backend.div(gradInputs[0], gradOutput, savedData[0]);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input
    override bool needsSavedOutput() { return false; }
}

/**
 * Square root operation: output = sqrt(input)
 * 
 * Forward: output = sqrt(input)
 * Backward: grad_input = grad_output / (2 * sqrt(input))
 */
class SqrtNode : OpNode
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sqrt requires 1 input");
        backend.sqrt(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Sqrt has 1 input");
        assert(savedData.length == 1, "Sqrt needs saved output");
        
        // d/dx sqrt(x) = 1 / (2 * sqrt(x))
        // savedData = [sqrt(x)] (output)
        
        // Compute 2 * sqrt(x)
        // TODO: Need a scalar multiplication operation
        // For now, we'll add the output to itself to get 2 * sqrt(x)
        auto twoSqrtBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto twoSqrt = TensorView(
            twoSqrtBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        backend.add(twoSqrt, savedData[0], savedData[0]);
        
        // grad_input = grad_output / (2 * sqrt(x))
        backend.div(gradInputs[0], gradOutput, twoSqrt);
        
        backend.free(twoSqrtBuffer);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return true; }  // Need output sqrt(x)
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
        // grad_input = grad_output * (input > 0)
        // savedData = [input]
        backend.mulMask(gradInputs[0], gradOutput, savedData[0]);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input for comparison
    override bool needsSavedOutput() { return false; }
}

/**
 * Sum reduction operation: output = sum(input, axis)
 * 
 * Forward: output = sum(input, axis)
 * Backward: grad_input = expand(grad_output) (broadcast back)
 */
class SumNode : OpNode
{
    size_t axis;
    
    this(size_t axis)
    {
        this.axis = axis;
    }
    
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sum requires 1 input");
        backend.sum(output, inputValues[0], axis);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Sum has 1 input");
        assert(savedData.length == 1, "Sum needs saved input for shape");
        
        // d/dx sum(x, axis) = 1 (broadcast to original shape)
        // We need to expand grad_output back to input shape
        // For now, we'll use a simple approach: iterate and copy
        
        auto inputShape = savedData[0];  // Just need the shape
        
        // Zero gradient first
        backend.zero(gradInputs[0]);
        
        // Broadcast grad_output to grad_input
        // This is essentially the inverse of sum
        auto gradInData = cast(float*)(cast(CPUBackend)backend).buffers[gradInputs[0].buffer.id].ptr;
        auto gradOutData = cast(float*)(cast(CPUBackend)backend).buffers[gradOutput.buffer.id].ptr;
        
        // Iterate over input shape and copy from output
        auto inIter = StrideIterator(gradInputs[0]);
        size_t[] inIndices = new size_t[gradInputs[0].dims.length];
        
        while (!inIter.empty)
        {
            // Get current input indices
            size_t temp = inIter.front - gradInputs[0].offset;
            foreach_reverse (i; 0 .. gradInputs[0].dims.length)
            {
                inIndices[i] = temp / gradInputs[0].strides[i];
                temp %= gradInputs[0].strides[i];
            }
            
            // Calculate output index (skip the reduced axis)
            size_t outLinearIdx = gradOutput.offset;
            size_t outIdx = 0;
            foreach (i; 0 .. gradInputs[0].dims.length)
            {
                if (i != axis)
                {
                    outLinearIdx += inIndices[i] * gradOutput.strides[outIdx];
                    outIdx++;
                }
            }
            
            // Copy gradient (broadcast)
            gradInData[inIter.front] = gradOutData[outLinearIdx];
            
            inIter.popFront();
        }
    }
    
    override bool needsSavedInputs() { return true; }  // Need input shape
    override bool needsSavedOutput() { return false; }
}

/**
 * Max reduction operation: output = max(input, axis)
 * 
 * Forward: output = max(input, axis)
 * Backward: grad_input = grad_output * (input == max) (mask)
 */
class MaxNode : OpNode
{
    size_t axis;
    
    this(size_t axis)
    {
        this.axis = axis;
    }
    
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Max requires 1 input");
        backend.max(output, inputValues[0], axis);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Max has 1 input");
        assert(savedData.length == 2, "Max needs saved input and output");
        
        // d/dx max(x, axis) = 1 where x == max, else 0
        // savedData = [input, output]
        
        auto inputView = savedData[0];
        auto outputView = savedData[1];
        
        // Zero gradient first
        backend.zero(gradInputs[0]);
        
        auto gradInData = cast(float*)(cast(CPUBackend)backend).buffers[gradInputs[0].buffer.id].ptr;
        auto gradOutData = cast(float*)(cast(CPUBackend)backend).buffers[gradOutput.buffer.id].ptr;
        auto inData = cast(float*)(cast(CPUBackend)backend).buffers[inputView.buffer.id].ptr;
        auto outData = cast(float*)(cast(CPUBackend)backend).buffers[outputView.buffer.id].ptr;
        
        // Iterate over input and set gradient where input == max
        auto inIter = StrideIterator(inputView);
        size_t[] inIndices = new size_t[inputView.dims.length];
        
        while (!inIter.empty)
        {
            // Get current input indices
            size_t temp = inIter.front - inputView.offset;
            foreach_reverse (i; 0 .. inputView.dims.length)
            {
                inIndices[i] = temp / inputView.strides[i];
                temp %= inputView.strides[i];
            }
            
            // Calculate output index (skip the reduced axis)
            size_t outLinearIdx = outputView.offset;
            size_t outIdx = 0;
            foreach (i; 0 .. inputView.dims.length)
            {
                if (i != axis)
                {
                    outLinearIdx += inIndices[i] * outputView.strides[outIdx];
                    outIdx++;
                }
            }
            
            // Set gradient if this element is the max
            if (inData[inIter.front] == outData[outLinearIdx])
            {
                gradInData[inIter.front] = gradOutData[outLinearIdx];
            }
            
            inIter.popFront();
        }
    }
    
    override bool needsSavedInputs() { return true; }  // Need input for comparison
    override bool needsSavedOutput() { return true; }  // Need output for comparison
}

// Smoke test - detailed tests are in tests/test_opgraph_nodes.d
unittest
{
    import std.stdio;
    writeln("OpGraph module loaded successfully");
}
