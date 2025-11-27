module optimizer;

import backend;
import opgraph;
import std.math : sqrt;

interface Optimizer
{
    void step(ParameterNode[] params);
    void zeroGrad(ParameterNode[] params);
}

class SGD : Optimizer  // param -= learningRate * grad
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

class AdamW : Optimizer
{
    Backend backend;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weightDecay;
    size_t t;  // timestep
    
    // Per-parameter state
    private TensorView[ParameterNode] m;  // first moment
    private TensorView[ParameterNode] v;  // second moment
    private BufferID[][ParameterNode] stateBuffers;  // track for cleanup
    
    this(Backend backend, float lr = 0.001f, float beta1 = 0.9f, float beta2 = 0.999f, 
         float eps = 1e-8f, float weightDecay = 0.01f)
    {
        this.backend = backend;
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.weightDecay = weightDecay;
        this.t = 0;
    }
    
    void step(ParameterNode[] params)
    {
        t++;
        
        // Bias correction terms
        float biasCorrection1 = 1.0f - beta1 ^^ t;
        float biasCorrection2 = 1.0f - beta2 ^^ t;
        float stepSize = lr / biasCorrection1;
        
        foreach (param; params)
        {
            if (!param.requiresGrad)
                continue;
            
            // Lazily initialize state
            if (param !in m)
            {
                initializeState(param);
            }
            
            auto mView = m[param];
            auto vView = v[param];
            size_t totalSize = param.grad.totalSize();
            
            // Download current values
            auto gradData = cast(float[])backend.download(param.grad.buffer, totalSize * float.sizeof);
            auto paramData = cast(float[])backend.download(param.data.buffer, totalSize * float.sizeof);
            auto mData = cast(float[])backend.download(mView.buffer, totalSize * float.sizeof);
            auto vData = cast(float[])backend.download(vView.buffer, totalSize * float.sizeof);
            
            // AdamW update (performed element-wise)
            foreach (i; 0 .. totalSize)
            {
                float g = gradData[i];
                
                // Update biased first moment estimate: m = beta1 * m + (1 - beta1) * g
                mData[i] = beta1 * mData[i] + (1.0f - beta1) * g;
                
                // Update biased second moment estimate: v = beta2 * v + (1 - beta2) * g^2
                vData[i] = beta2 * vData[i] + (1.0f - beta2) * g * g;
                
                // Compute bias-corrected second moment estimate
                float vHat = vData[i] / biasCorrection2;
                
                // AdamW weight decay (decoupled from gradient)
                paramData[i] -= lr * weightDecay * paramData[i];
                
                // Adam update: param -= stepSize * m / (sqrt(vHat) + eps)
                paramData[i] -= stepSize * mData[i] / (sqrt(vHat) + eps);
            }
            
            // Upload updated values
            backend.upload(param.data.buffer, cast(const ubyte[])paramData);
            backend.upload(mView.buffer, cast(const ubyte[])mData);
            backend.upload(vView.buffer, cast(const ubyte[])vData);
        }
    }
    
    void zeroGrad(ParameterNode[] params)
    {
        foreach (param; params)
        {
            backend.zero(param.grad);
        }
    }
    
    private void initializeState(ParameterNode param)
    {
        size_t bytes = param.grad.totalSize() * param.grad.elementSize;
        
        // Allocate m (first moment)
        auto mBuffer = backend.allocate(bytes);
        auto mView = TensorView(
            mBuffer,
            param.grad.dims,
            param.grad.strides,
            0,
            param.grad.elementSize
        );
        backend.zero(mView);
        
        // Allocate v (second moment)
        auto vBuffer = backend.allocate(bytes);
        auto vView = TensorView(
            vBuffer,
            param.grad.dims,
            param.grad.strides,
            0,
            param.grad.elementSize
        );
        backend.zero(vView);
        
        m[param] = mView;
        v[param] = vView;
        stateBuffers[param] = [mBuffer, vBuffer];
    }
    
    /**
     * Reset optimizer state (useful when starting fresh training).
     */
    void resetState()
    {
        foreach (param, buffers; stateBuffers)
        {
            foreach (buf; buffers)
                backend.free(buf);
        }
        m.clear();
        v.clear();
        stateBuffers.clear();
        t = 0;
    }
}

@("AdamW optimizer")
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
    
    // Create optimizer with no weight decay for simpler testing
    auto optimizer = new AdamW(backend, 0.1f, 0.9f, 0.999f, 1e-8f, 0.0f);
    
    // Step
    optimizer.step([param]);
    
    // After first step with these hyperparameters:
    // m = 0.1 * grad = [0.01, 0.02, 0.03]
    // v = 0.001 * grad^2 = [0.00001, 0.00004, 0.00009]
    // biasCorrection1 = 0.1, biasCorrection2 = 0.001
    // stepSize = 0.1 / 0.1 = 1.0
    // vHat = v / 0.001 = [0.01, 0.04, 0.09]
    // update = stepSize * m / (sqrt(vHat) + eps) ≈ m / sqrt(vHat) = [0.1, 0.1, 0.1]
    // new_param ≈ [0.9, 1.9, 2.9]
    
    auto result = cast(float[])backend.download(dataBuffer, 3 * float.sizeof);
    
    // Values should have decreased (moved in direction of negative gradient)
    result[0].should.be.approximately(0.9f, error=0.01);
    result[1].should.be.approximately(1.9f, error=0.01);
    result[2].should.be.approximately(2.9f, error=0.01);
    
    // Zero gradient
    optimizer.zeroGrad([param]);
    auto grad = cast(float[])backend.download(gradBuffer, 3 * float.sizeof);
    grad.should.equal([0.0f, 0.0f, 0.0f]);
    
    // Cleanup
    optimizer.resetState();
    backend.free(dataBuffer);
    backend.free(gradBuffer);
}

@("AdamW with weight decay")
unittest
{
    import dshould;
    
    auto backend = new CPUBackend();
    
    // Create a parameter with larger values to see weight decay effect
    auto dataBuffer = backend.allocate(2 * float.sizeof);
    auto gradBuffer = backend.allocate(2 * float.sizeof);
    auto dataView = TensorView(dataBuffer, [2UL].idup, [1UL].idup, 0, float.sizeof);
    auto gradView = TensorView(gradBuffer, [2UL].idup, [1UL].idup, 0, float.sizeof);
    
    backend.uploadFloats(dataBuffer, [10.0f, 10.0f]);
    backend.uploadFloats(gradBuffer, [0.0f, 0.0f]);  // Zero gradient to isolate weight decay
    
    auto param = new ParameterNode(dataView, gradView);
    
    // Create optimizer with weight decay
    auto optimizer = new AdamW(backend, 0.1f, 0.9f, 0.999f, 1e-8f, 0.1f);
    
    // Step with zero gradient - only weight decay should apply
    optimizer.step([param]);
    
    // Weight decay: param -= lr * weightDecay * param = 10 - 0.1 * 0.1 * 10 = 10 - 0.1 = 9.9
    // (Adam update with zero gradient is also zero)
    auto result = cast(float[])backend.download(dataBuffer, 2 * float.sizeof);
    
    result[0].should.be.approximately(9.9f, error=0.01);
    result[1].should.be.approximately(9.9f, error=0.01);
    
    optimizer.resetState();
    backend.free(dataBuffer);
    backend.free(gradBuffer);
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
