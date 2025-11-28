/**
 * OpGraph - Passive computation graph structure.
 * OpNodes describe operations, Evaluator executes them.
 */
module opgraph;

import backend;
import dshould;

abstract class OpNode
{
    OpNode[] inputs;
    
    abstract void forward(Backend backend, TensorView output, TensorView[] inputValues);
    abstract void backward(Backend backend, TensorView[] gradInputs, TensorView gradOutput, TensorView[] savedData);
    abstract bool needsSavedInputs();
    abstract bool needsSavedOutput();
    abstract size_t[] outputShape(TensorView[] inputValues);
}

class ParameterNode : OpNode
{
    TensorView data;  // Persistent parameter buffer
    TensorView grad;  // Persistent gradient buffer
    bool requiresGrad;  // Whether to compute gradients for this parameter
    
    this(TensorView data, TensorView grad, bool requiresGrad = true)
    {
        this.data = data;
        this.grad = grad;
        this.requiresGrad = requiresGrad;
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 0, "Parameter node has no inputs");
        return data.dims.dup;
    }
}

class AddNode : OpNode  // output = a + b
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Add requires 2 inputs");
        return inputValues[0].dims.dup;
    }
}

class MulNode : OpNode  // output = a * b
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Mul requires 2 inputs");
        return inputValues[0].dims.dup;
    }
}

/**
 * Unary operation pattern:
 * 1. Forward: Call backend operation
 * 2. Backward: Compute gradient w.r.t. input
 * 3. needsSavedInputs: true if backward needs input value
 * 4. needsSavedOutput: true if backward needs output value
 * 
 * To add a new unary op (e.g., sin):
 * 1. Add method to Backend interface: void sin(TensorView out, TensorView in)
 * 2. Implement in CPUBackend: unaryOp!(a => sin(a))
 * 3. Implement in GLBackend: dispatchElementwise("sin(in_a.data[in_a_idx])", ...)
 * 4. Create SinNode below with appropriate backward: cos(x) * gradOutput
 */
class NegNode : OpNode  // output = -input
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Neg requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class ExpNode : OpNode  // output = exp(input)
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Exp requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class SubNode : OpNode  // output = a - b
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Sub requires 2 inputs");
        return inputValues[0].dims.dup;
    }
}

class DivNode : OpNode  // output = a / b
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Div requires 2 inputs");
        return inputValues[0].dims.dup;
    }
}

class LogNode : OpNode  // output = log(input)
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Log requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class SinNode : OpNode  // output = sin(input)
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sin requires 1 input");
        backend.sin(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Sin has 1 input");
        assert(savedData.length == 1, "Sin needs saved input");
        
        // d/dx sin(x) = cos(x)
        // savedData = [x] (input)
        
        // Compute cos(input)
        auto cosBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto cosView = TensorView(
            cosBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        backend.cos(cosView, savedData[0]);
        
        // grad_input = grad_output * cos(x)
        backend.mul(gradInputs[0], gradOutput, cosView);
        
        backend.free(cosBuffer);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input for cos(x)
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sin requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class TanhNode : OpNode  // output = tanh(input)
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Tanh requires 1 input");
        backend.tanh(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Tanh has 1 input");
        assert(savedData.length == 1, "Tanh needs saved output");
        
        // d/dx tanh(x) = 1 - tanh(x)^2
        // savedData = [tanh(x)] (output)
        
        // Compute tanh(x)^2
        auto tanhSquaredBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto tanhSquaredView = TensorView(
            tanhSquaredBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        backend.mul(tanhSquaredView, savedData[0], savedData[0]);
        
        // Compute 1 - tanh(x)^2
        auto onesBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto onesView = TensorView(
            onesBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        float[] ones = new float[savedData[0].totalSize()];
        ones[] = 1.0f;
        backend.upload(onesBuffer, cast(const ubyte[])ones);
        
        auto derivBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto derivView = TensorView(
            derivBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        backend.sub(derivView, onesView, tanhSquaredView);
        
        // grad_input = grad_output * (1 - tanh(x)^2)
        backend.mul(gradInputs[0], gradOutput, derivView);
        
        backend.free(tanhSquaredBuffer);
        backend.free(onesBuffer);
        backend.free(derivBuffer);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return true; }  // Need tanh(x) for backward
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Tanh requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class CosNode : OpNode  // output = cos(input)
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Cos requires 1 input");
        backend.cos(output, inputValues[0]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Cos has 1 input");
        assert(savedData.length == 1, "Cos needs saved input");
        
        // d/dx cos(x) = -sin(x)
        // savedData = [x] (input)
        
        // Compute sin(input)
        auto sinBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto sinView = TensorView(
            sinBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        backend.sin(sinView, savedData[0]);
        
        // Compute -sin(x)
        auto negSinBuffer = backend.allocate(savedData[0].totalSize() * savedData[0].elementSize);
        auto negSinView = TensorView(
            negSinBuffer,
            savedData[0].dims,
            savedData[0].strides,
            0,
            savedData[0].elementSize
        );
        backend.neg(negSinView, sinView);
        
        // grad_input = grad_output * (-sin(x))
        backend.mul(gradInputs[0], gradOutput, negSinView);
        
        backend.free(sinBuffer);
        backend.free(negSinBuffer);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input for sin(x)
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Cos requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class SqrtNode : OpNode  // output = sqrt(input)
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sqrt requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class ReluNode : OpNode  // output = max(0, input)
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
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Relu requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class SumNode : OpNode  // output = sum(input, axis)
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
        // Broadcast grad_output back to input shape
        backend.broadcast(gradInputs[0], gradOutput, axis);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input shape
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sum requires 1 input");
        assert(axis < inputValues[0].dims.length, "Axis out of bounds");
        
        size_t[] outputDims;
        outputDims.reserve(inputValues[0].dims.length - 1);
        foreach (i; 0 .. inputValues[0].dims.length)
        {
            if (i != axis)
                outputDims ~= inputValues[0].dims[i];
        }
        return outputDims;
    }
}

class MaxNode : OpNode  // output = max(input, axis)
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
        backend.maxBackward(gradInputs[0], gradOutput, savedData[0], savedData[1], axis);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input for comparison
    override bool needsSavedOutput() { return true; }  // Need output for comparison
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Max requires 1 input");
        assert(axis < inputValues[0].dims.length, "Axis out of bounds");
        
        size_t[] outputDims;
        outputDims.reserve(inputValues[0].dims.length - 1);
        foreach (i; 0 .. inputValues[0].dims.length)
        {
            if (i != axis)
                outputDims ~= inputValues[0].dims[i];
        }
        return outputDims;
    }
}

class SigmoidNode : OpNode  // output = 1 / (1 + exp(-input))
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sigmoid requires 1 input");
        auto input = inputValues[0];
        
        // sigmoid(x) = 1 / (1 + exp(-x))
        
        // Compute -x
        auto negBuffer = backend.allocate(input.totalSize() * input.elementSize);
        auto negView = TensorView(negBuffer, input.dims, input.strides, 0, input.elementSize);
        backend.neg(negView, input);
        
        // Compute exp(-x)
        auto expBuffer = backend.allocate(input.totalSize() * input.elementSize);
        auto expView = TensorView(expBuffer, input.dims, input.strides, 0, input.elementSize);
        backend.exp(expView, negView);
        
        // Compute 1 + exp(-x)
        auto onesBuffer = backend.allocate(input.totalSize() * input.elementSize);
        auto onesView = TensorView(onesBuffer, input.dims, input.strides, 0, input.elementSize);
        float[] ones = new float[input.totalSize()];
        ones[] = 1.0f;
        backend.upload(onesBuffer, cast(const ubyte[])ones);
        
        auto onePlusExpBuffer = backend.allocate(input.totalSize() * input.elementSize);
        auto onePlusExpView = TensorView(onePlusExpBuffer, input.dims, input.strides, 0, input.elementSize);
        backend.add(onePlusExpView, onesView, expView);
        
        // Compute 1 / (1 + exp(-x))
        backend.div(output, onesView, onePlusExpView);
        
        backend.free(negBuffer);
        backend.free(expBuffer);
        backend.free(onesBuffer);
        backend.free(onePlusExpBuffer);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Sigmoid has 1 input");
        assert(savedData.length == 1, "Sigmoid needs saved output");
        
        // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
        // savedData = [sigmoid(x)] (output)
        auto sigmoidOutput = savedData[0];
        
        // Compute 1 - sigmoid(x)
        auto onesBuffer = backend.allocate(sigmoidOutput.totalSize() * sigmoidOutput.elementSize);
        auto onesView = TensorView(onesBuffer, sigmoidOutput.dims, sigmoidOutput.strides, 0, sigmoidOutput.elementSize);
        float[] ones = new float[sigmoidOutput.totalSize()];
        ones[] = 1.0f;
        backend.upload(onesBuffer, cast(const ubyte[])ones);
        
        auto oneMinusSigmoidBuffer = backend.allocate(sigmoidOutput.totalSize() * sigmoidOutput.elementSize);
        auto oneMinusSigmoidView = TensorView(oneMinusSigmoidBuffer, sigmoidOutput.dims, sigmoidOutput.strides, 0, sigmoidOutput.elementSize);
        backend.sub(oneMinusSigmoidView, onesView, sigmoidOutput);
        
        // Compute sigmoid(x) * (1 - sigmoid(x))
        auto derivBuffer = backend.allocate(sigmoidOutput.totalSize() * sigmoidOutput.elementSize);
        auto derivView = TensorView(derivBuffer, sigmoidOutput.dims, sigmoidOutput.strides, 0, sigmoidOutput.elementSize);
        backend.mul(derivView, sigmoidOutput, oneMinusSigmoidView);
        
        // grad_input = grad_output * derivative
        backend.mul(gradInputs[0], gradOutput, derivView);
        
        backend.free(onesBuffer);
        backend.free(oneMinusSigmoidBuffer);
        backend.free(derivBuffer);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return true; }  // Need sigmoid(x) for backward
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Sigmoid requires 1 input");
        return inputValues[0].dims.dup;
    }
}

class BroadcastNode : OpNode  // output = broadcast(input, axis, newSize)
{
    size_t axis;
    size_t newSize;
    
    this(size_t axis, size_t newSize)
    {
        this.axis = axis;
        this.newSize = newSize;
    }
    
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Broadcast requires 1 input");
        backend.broadcast(output, inputValues[0], axis);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Broadcast has 1 input");
        // Sum along the broadcast axis to get gradient for input
        backend.sum(gradInputs[0], gradOutput, axis);
    }
    
    override bool needsSavedInputs() { return false; }
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Broadcast requires 1 input");
        auto input = inputValues[0];
        assert(axis <= input.dims.length, "Axis out of bounds");
        
        // Insert new dimension at axis position
        size_t[] outputDims = input.dims[0..axis].dup ~ newSize ~ input.dims[axis..$].dup;
        return outputDims;
    }
}

class SliceNode : OpNode  // output = input[..., start:start+count, ...] along axis
{
    size_t axis;
    size_t start;
    size_t count;
    
    this(size_t axis, size_t start, size_t count)
    {
        this.axis = axis;
        this.start = start;
        this.count = count;
    }
    
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Slice requires 1 input");
        auto input = inputValues[0];
        
        assert(axis < input.dims.length, "Axis out of bounds");
        assert(start + count <= input.dims[axis], "Slice out of bounds");
        
        // Build start/end arrays for all dimensions
        size_t[] starts = new size_t[input.dims.length];
        size_t[] ends = new size_t[input.dims.length];
        
        foreach (i; 0 .. input.dims.length)
        {
            if (i == axis)
            {
                starts[i] = start;
                ends[i] = start + count;
            }
            else
            {
                starts[i] = 0;
                ends[i] = input.dims[i];
            }
        }
        
        // Create sliced view
        auto slicedView = backend.slice(input, starts, ends);
        
        // Copy to output
        backend.copy(output, slicedView);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 1, "Slice has 1 input");
        assert(savedData.length == 1, "Slice needs saved input for shape");
        
        auto input = savedData[0];
        auto gradInput = gradInputs[0];
        
        // Zero the entire gradient input
        backend.zero(gradInput);
        
        // Build start/end arrays for slicing gradInput (same region as forward)
        size_t[] starts = new size_t[input.dims.length];
        size_t[] ends = new size_t[input.dims.length];
        
        foreach (i; 0 .. input.dims.length)
        {
            if (i == axis)
            {
                starts[i] = start;
                ends[i] = start + count;
            }
            else
            {
                starts[i] = 0;
                ends[i] = input.dims[i];
            }
        }
        
        // Create sliced view of gradInput (same region as forward slice)
        auto gradInputSlice = backend.slice(gradInput, starts, ends);
        
        // Copy gradOutput into the sliced region (scatter gradient back)
        backend.copy(gradInputSlice, gradOutput);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input shape for backward
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 1, "Slice requires 1 input");
        auto input = inputValues[0];
        
        assert(axis < input.dims.length, "Axis out of bounds");
        assert(start + count <= input.dims[axis], "Slice out of bounds");
        
        // Output shape is input shape with axis dimension reduced
        size_t[] outputDims = input.dims.dup;
        outputDims[axis] = count;
        
        return outputDims;
    }
}

class ConcatNode : OpNode  // output = concat(a, b, axis)
{
    size_t axis;
    
    this(size_t axis)
    {
        this.axis = axis;
    }
    
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Concat requires 2 inputs");
        backend.concat(output, inputValues[0], inputValues[1], axis);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 2, "Concat has 2 inputs");
        assert(savedData.length == 2, "Concat needs saved inputs for shapes");
        
        auto a = savedData[0];
        auto b = savedData[1];
        
        // Split gradient back to inputs
        // grad_a = gradOutput[..., 0:a.dims[axis], ...]
        // grad_b = gradOutput[..., a.dims[axis]:, ...]
        
        // Build slice ranges for grad_a
        size_t[] aStarts = new size_t[gradOutput.dims.length];
        size_t[] aEnds = new size_t[gradOutput.dims.length];
        foreach (i; 0 .. gradOutput.dims.length)
        {
            aStarts[i] = 0;
            aEnds[i] = (i == axis) ? a.dims[axis] : gradOutput.dims[i];
        }
        auto gradA_slice = backend.slice(gradOutput, aStarts, aEnds);
        backend.copy(gradInputs[0], gradA_slice);
        
        // Build slice ranges for grad_b
        size_t[] bStarts = new size_t[gradOutput.dims.length];
        size_t[] bEnds = new size_t[gradOutput.dims.length];
        foreach (i; 0 .. gradOutput.dims.length)
        {
            bStarts[i] = (i == axis) ? a.dims[axis] : 0;
            bEnds[i] = gradOutput.dims[i];
        }
        auto gradB_slice = backend.slice(gradOutput, bStarts, bEnds);
        backend.copy(gradInputs[1], gradB_slice);
    }
    
    override bool needsSavedInputs() { return true; }  // Need input shapes
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "Concat requires 2 inputs");
        auto a = inputValues[0];
        auto b = inputValues[1];
        
        assert(axis < a.dims.length, "Axis out of bounds");
        assert(a.dims.length == b.dims.length, "Inputs must have same rank");
        
        // Validate all dimensions except axis match
        foreach (i; 0 .. a.dims.length)
        {
            if (i != axis)
            {
                assert(a.dims[i] == b.dims[i], "Non-concat dimensions must match");
            }
        }
        
        // Output shape: same as inputs except concat axis is sum
        size_t[] outputDims = a.dims.dup;
        outputDims[axis] = a.dims[axis] + b.dims[axis];
        
        return outputDims;
    }
}

class MatMulNode : OpNode  // output = a @ b
{
    override void forward(Backend backend, TensorView output, TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "MatMul requires 2 inputs");
        backend.matmul(output, inputValues[0], inputValues[1]);
    }
    
    override void backward(
        Backend backend,
        TensorView[] gradInputs,
        TensorView gradOutput,
        TensorView[] savedData
    )
    {
        assert(gradInputs.length == 2, "MatMul has 2 inputs");
        assert(savedData.length == 2, "MatMul needs saved inputs");
        
        // d/da (a @ b) = grad_output @ b^T
        // d/db (a @ b) = a^T @ grad_output
        // savedData = [a, b] (inputs)
        
        auto a = savedData[0];
        auto b = savedData[1];
        
        // For batched matmul, we transpose only the last 2 dimensions
        size_t numDims = a.dims.length;
        
        // Create permutation for transpose: [...batch dims..., -1, -2] -> [...batch dims..., -2, -1]
        size_t[] transposeAxes = new size_t[numDims];
        foreach (i; 0 .. numDims - 2)
            transposeAxes[i] = i;  // Keep batch dims in order
        transposeAxes[$ - 2] = numDims - 1;  // Swap last two
        transposeAxes[$ - 1] = numDims - 2;
        
        // grad_a = grad_output @ b^T
        auto bT = backend.permute(b, transposeAxes);
        backend.matmul(gradInputs[0], gradOutput, bT);
        
        // grad_b = a^T @ grad_output
        auto aT = backend.permute(a, transposeAxes);
        backend.matmul(gradInputs[1], aT, gradOutput);
    }
    
    override bool needsSavedInputs() { return true; }  // Need both a and b
    override bool needsSavedOutput() { return false; }
    
    override size_t[] outputShape(TensorView[] inputValues)
    {
        assert(inputValues.length == 2, "MatMul requires 2 inputs");
        assert(inputValues[0].dims.length >= 2, "MatMul requires at least 2D tensors");
        assert(inputValues[1].dims.length >= 2, "MatMul requires at least 2D tensors");
        
        // Validate batch dimensions match
        size_t numBatchDims = inputValues[0].dims.length - 2;
        assert(inputValues[1].dims.length - 2 == numBatchDims, "Batch dimensions must match");
        
        foreach (i; 0 .. numBatchDims)
        {
            assert(inputValues[0].dims[i] == inputValues[1].dims[i], 
                   "Batch dimension must match");
        }
        
        // Validate matrix dimensions
        assert(inputValues[0].dims[$ - 1] == inputValues[1].dims[$ - 2], 
               "Inner dimensions must match");
        
        // Output shape: [...batch dims..., M, N]
        size_t[] outputDims = new size_t[inputValues[0].dims.length];
        foreach (i; 0 .. numBatchDims)
            outputDims[i] = inputValues[0].dims[i];
        outputDims[$ - 2] = inputValues[0].dims[$ - 2];  // M
        outputDims[$ - 1] = inputValues[1].dims[$ - 1];  // N
        
        return outputDims;
    }
}

// Smoke test - detailed tests are in tests/test_opgraph_nodes.d
unittest
{
    import std.stdio;
    writeln("OpGraph module loaded successfully");
}
