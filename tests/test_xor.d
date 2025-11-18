/**
 * XOR training test - end-to-end integration test using TypedBuilder.
 */
module test_xor;

import std.stdio;
import std.math : abs;
import dshould;
import backend;
import builder;
import symbolic;

@("XOR training with TypedBuilder - pure API")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // XOR dataset: 4 samples, 2 inputs, 1 output
    // [0, 0] -> 0
    // [0, 1] -> 1
    // [1, 0] -> 1
    // [1, 1] -> 0
    
    // Allocate and initialize data
    auto x = builder.allocate!(float, value!4, value!2)([4, 2]);
    auto y = builder.allocate!(float, value!4, value!1)([4, 1]);
    
    builder.upload(x, [
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    ]);
    builder.upload(y, [0.0f, 1.0f, 1.0f, 0.0f]);
    
    // Initialize weights
    auto w1 = builder.allocate!(float, value!2, value!4)([2, 4]);
    auto w2 = builder.allocate!(float, value!4, value!1)([4, 1]);
    
    builder.upload(w1, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);
    builder.upload(w2, [0.3f, -0.5f, 0.4f, -0.2f]);
    
    float learningRate = 0.1f;
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    
    foreach (epoch; 0 .. 1000)
    {
        // Forward pass - pure functional style!
        // h1 = x @ w1
        auto h1Buffer = backend.allocate(16 * float.sizeof);
        auto h1View = TensorView(h1Buffer, [4UL, 4UL].idup, [4UL, 1UL].idup, 0, float.sizeof);
        backend.matmul(h1View, x.view, w1.view);
        auto h1 = TensorValue!(float, value!4, value!4)(h1View);
        
        // a1 = relu(h1)
        auto a1 = builder.relu(h1);
        
        // pred = a1 @ w2
        auto predBuffer = backend.allocate(4 * float.sizeof);
        auto predView = TensorView(predBuffer, [4UL, 1UL].idup, [1UL, 1UL].idup, 0, float.sizeof);
        backend.matmul(predView, a1.view, w2.view);
        auto pred = TensorValue!(float, value!4, value!1)(predView);
        
        // diff = pred - y
        auto diff = builder.sub(pred, y);
        
        // loss = diff * diff
        auto loss = builder.mul(diff, diff);
        
        // Compute total loss
        auto lossData = builder.download(loss);
        float totalLoss = 0.0f;
        foreach (l; lossData)
            totalLoss += l;
        
        if (epoch == 0)
            initialLoss = totalLoss;
        if (epoch == 999)
            finalLoss = totalLoss;
        
        // Backward pass
        // grad_diff = 2 * diff
        auto grad_pred = builder.add(diff, diff);
        
        // grad_a1 = grad_pred @ w2^T
        auto w2T = backend.permute(w2.view, [1, 0]);
        auto grad_a1Buffer = backend.allocate(16 * float.sizeof);
        auto grad_a1View = TensorView(grad_a1Buffer, [4UL, 4UL].idup, [4UL, 1UL].idup, 0, float.sizeof);
        backend.matmul(grad_a1View, grad_pred.view, w2T);
        auto grad_a1 = TensorValue!(float, value!4, value!4)(grad_a1View);
        
        // grad_w2 = a1^T @ grad_pred
        auto a1T = backend.permute(a1.view, [1, 0]);
        auto grad_w2Buffer = backend.allocate(4 * float.sizeof);
        auto grad_w2View = TensorView(grad_w2Buffer, [4UL, 1UL].idup, [1UL, 1UL].idup, 0, float.sizeof);
        backend.matmul(grad_w2View, a1T, grad_pred.view);
        
        // grad_h1 = grad_a1 * (h1 > 0)
        auto grad_h1Buffer = backend.allocate(16 * float.sizeof);
        auto grad_h1View = TensorView(grad_h1Buffer, [4UL, 4UL].idup, [4UL, 1UL].idup, 0, float.sizeof);
        backend.mulMask(grad_h1View, grad_a1.view, h1.view);
        
        // grad_w1 = x^T @ grad_h1
        auto xT = backend.permute(x.view, [1, 0]);
        auto grad_w1Buffer = backend.allocate(8 * float.sizeof);
        auto grad_w1View = TensorView(grad_w1Buffer, [2UL, 4UL].idup, [4UL, 1UL].idup, 0, float.sizeof);
        backend.matmul(grad_w1View, xT, grad_h1View);
        
        // Update weights: w -= lr * grad
        auto grad_w1_data = cast(float[])backend.download(grad_w1Buffer, 8 * float.sizeof);
        auto w1_data = builder.download(w1);
        foreach (i; 0 .. w1_data.length)
            w1_data[i] -= learningRate * grad_w1_data[i];
        builder.upload(w1, w1_data);
        
        auto grad_w2_data = cast(float[])backend.download(grad_w2Buffer, 4 * float.sizeof);
        auto w2_data = builder.download(w2);
        foreach (i; 0 .. w2_data.length)
            w2_data[i] -= learningRate * grad_w2_data[i];
        builder.upload(w2, w2_data);
        
        // Cleanup intermediate tensors
        backend.free(h1Buffer);
        builder.free(a1);
        backend.free(predBuffer);
        builder.free(diff);
        builder.free(loss);
        builder.free(grad_pred);
        backend.free(grad_a1Buffer);
        backend.free(grad_w2Buffer);
        backend.free(grad_h1Buffer);
        backend.free(grad_w1Buffer);
    }
    
    writeln("XOR Training (TypedBuilder - Pure API):");
    writeln("  Initial loss: ", initialLoss);
    writeln("  Final loss: ", finalLoss);
    
    // Loss should decrease significantly
    (finalLoss < initialLoss * 0.1).should.be(true);
    
    // Cleanup
    builder.free(x);
    builder.free(y);
    builder.free(w1);
    builder.free(w2);
}
