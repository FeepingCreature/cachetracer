/**
 * Optimizer interface and implementations.
 */
module optimizer;

import backend;
import opgraph;

/**
 * Base optimizer interface.
 */
interface Optimizer
{
    /**
     * Update parameters based on their gradients.
     */
    void step(ParameterNode[] params);
    
    /**
     * Zero all parameter gradients.
     */
    void zeroGrad(ParameterNode[] params);
}

/**
 * Stochastic Gradient Descent optimizer.
 * 
 * Updates: param = param - learningRate * grad
 */
class SGD : Optimizer
{
    Backend backend;
    float learningRate;
    
    this(Backend backend, float learningRate)
    {
        this.backend = backend;
        this.learningRate = learningRate;
    }
    
    void step(ParameterNode[] params)
    {
        foreach (param; params)
        {
            // param.data -= learningRate * param.grad
            
            // Allocate temporary buffer for scaled gradient
            auto scaledGradBuffer = backend.allocate(param.grad.totalSize() * param.grad.elementSize);
            auto scaledGrad = TensorView(
                scaledGradBuffer,
                param.grad.dims,
                param.grad.strides,
                0,
                param.grad.elementSize
            );
            
            // Scale gradient by learning rate
            auto gradData = cast(float*)backend.download(param.grad.buffer, param.grad.totalSize() * float.sizeof).ptr;
            float[] scaledData = new float[param.grad.totalSize()];
            foreach (i; 0 .. param.grad.totalSize())
            {
                scaledData[i] = learningRate * gradData[i];
            }
            backend.upload(scaledGradBuffer, cast(const ubyte[])scaledData);
            
            // Subtract from parameters
            auto tempBuffer = backend.allocate(param.data.totalSize() * param.data.elementSize);
            auto temp = TensorView(
                tempBuffer,
                param.data.dims,
                param.data.strides,
                0,
                param.data.elementSize
            );
            backend.sub(temp, param.data, scaledGrad);
            backend.copy(param.data, temp);
            
            backend.free(scaledGradBuffer);
            backend.free(tempBuffer);
        }
    }
    
    void zeroGrad(ParameterNode[] params)
    {
        foreach (param; params)
        {
            backend.zero(param.grad);
        }
    }
}

@("SGD optimizer")
unittest
{
    import dshould;
    
    auto backend = new CPUBackend();
    
    // Create a parameter
    auto dataBuffer = backend.allocate(3 * float.sizeof);
    auto gradBuffer = backend.allocate(3 * float.sizeof);
    auto dataView = TensorView(dataBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    auto gradView = TensorView(gradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    
    backend.uploadFloats(dataBuffer, [1.0f, 2.0f, 3.0f]);
    backend.uploadFloats(gradBuffer, [0.1f, 0.2f, 0.3f]);
    
    auto param = new ParameterNode(dataView, gradView);
    
    // Create optimizer
    auto optimizer = new SGD(backend, 0.1f);
    
    // Step
    optimizer.step([param]);
    
    // Check updated values: [1.0 - 0.1*0.1, 2.0 - 0.1*0.2, 3.0 - 0.1*0.3]
    auto result = cast(float[])backend.download(dataBuffer, 3 * float.sizeof);
    result[0].should.be.approximately(0.99f, error=1e-5);
    result[1].should.be.approximately(1.98f, error=1e-5);
    result[2].should.be.approximately(2.97f, error=1e-5);
    
    // Check gradient is still there (not zeroed)
    auto grad = cast(float[])backend.download(gradBuffer, 3 * float.sizeof);
    grad.should.equal([0.1f, 0.2f, 0.3f]);
    
    // Zero gradient
    optimizer.zeroGrad([param]);
    grad = cast(float[])backend.download(gradBuffer, 3 * float.sizeof);
    grad.should.equal([0.0f, 0.0f, 0.0f]);
    
    backend.free(dataBuffer);
    backend.free(gradBuffer);
}
