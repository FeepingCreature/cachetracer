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

@("XOR training with TypedBuilder")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // XOR dataset: 4 samples, 2 inputs, 1 output
    // [0, 0] -> 0
    // [0, 1] -> 1
    // [1, 0] -> 1
    // [1, 1] -> 0
    
    // Allocate tensors with compile-time shape checking
    auto x = builder.allocate!(float, value!4, value!2)([4, 2]);
    auto y = builder.allocate!(float, value!4, value!1)([4, 1]);
    auto w1 = builder.allocate!(float, value!2, value!4)([2, 4]);
    auto w2 = builder.allocate!(float, value!4, value!1)([4, 1]);
    
    // Upload data
    builder.upload(x, [
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    ]);
    builder.upload(y, [0.0f, 1.0f, 1.0f, 0.0f]);
    
    // Initialize weights
    builder.upload(w1, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);
    builder.upload(w2, [0.3f, -0.5f, 0.4f, -0.2f]);
    
    // Allocate intermediate tensors
    auto h1 = builder.allocate!(float, value!4, value!4)([4, 4]);  // x @ w1
    auto a1 = builder.allocate!(float, value!4, value!4)([4, 4]);  // relu(h1)
    auto pred = builder.allocate!(float, value!4, value!1)([4, 1]); // a1 @ w2
    auto diff = builder.allocate!(float, value!4, value!1)([4, 1]); // pred - y
    auto loss = builder.allocate!(float, value!4, value!1)([4, 1]); // diff^2
    
    // Allocate gradient tensors
    auto grad_w1 = builder.allocate!(float, value!2, value!4)([2, 4]);
    auto grad_w2 = builder.allocate!(float, value!4, value!1)([4, 1]);
    auto grad_pred = builder.allocate!(float, value!4, value!1)([4, 1]);
    auto grad_a1 = builder.allocate!(float, value!4, value!4)([4, 4]);
    auto grad_h1 = builder.allocate!(float, value!4, value!4)([4, 4]);
    
    // Temporary buffers for gradient computation
    auto temp1 = builder.allocate!(float, value!4, value!4)([4, 4]);
    auto temp2 = builder.allocate!(float, value!2, value!4)([2, 4]);
    auto temp3 = builder.allocate!(float, value!4, value!1)([4, 1]);
    
    float learningRate = 0.1f;
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    
    foreach (epoch; 0 .. 1000)
    {
        // Forward pass
        // h1 = x @ w1
        auto xT = backend.permute(x.view, [1, 0]); // Transpose for matmul
        backend.matmul(h1.view, x.view, w1.view);
        
        // a1 = relu(h1)
        builder.relu(a1, h1);
        
        // pred = a1 @ w2
        backend.matmul(pred.view, a1.view, w2.view);
        
        // diff = pred - y
        builder.sub(diff, pred, y);
        
        // loss = diff * diff
        builder.mul(loss, diff, diff);
        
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
        // grad_loss = 1 (implicit)
        // grad_diff = 2 * diff
        builder.add(grad_pred, diff, diff); // 2 * diff
        
        // grad_pred flows back through matmul: a1 @ w2
        // grad_a1 = grad_pred @ w2^T
        auto w2T = backend.permute(w2.view, [1, 0]);
        backend.matmul(grad_a1.view, grad_pred.view, w2T);
        
        // grad_w2 = a1^T @ grad_pred
        auto a1T = backend.permute(a1.view, [1, 0]);
        backend.matmul(grad_w2.view, a1T, grad_pred.view);
        
        // grad_a1 flows back through relu
        // grad_h1 = grad_a1 * (h1 > 0)
        backend.mulMask(grad_h1.view, grad_a1.view, h1.view);
        
        // grad_h1 flows back through matmul: x @ w1
        // grad_w1 = x^T @ grad_h1
        auto xT2 = backend.permute(x.view, [1, 0]);
        backend.matmul(grad_w1.view, xT2, grad_h1.view);
        
        // Update weights: w -= lr * grad
        // w1 -= lr * grad_w1
        auto grad_w1_data = builder.download(grad_w1);
        auto w1_data = builder.download(w1);
        foreach (i; 0 .. w1_data.length)
            w1_data[i] -= learningRate * grad_w1_data[i];
        builder.upload(w1, w1_data);
        
        // w2 -= lr * grad_w2
        auto grad_w2_data = builder.download(grad_w2);
        auto w2_data = builder.download(w2);
        foreach (i; 0 .. w2_data.length)
            w2_data[i] -= learningRate * grad_w2_data[i];
        builder.upload(w2, w2_data);
    }
    
    writeln("XOR Training (TypedBuilder):");
    writeln("  Initial loss: ", initialLoss);
    writeln("  Final loss: ", finalLoss);
    
    // Loss should decrease significantly
    (finalLoss < initialLoss * 0.1).should.be(true);
    
    // Test final predictions
    auto predictions = builder.download(pred);
    
    writeln("  Predictions:");
    writeln("    [0, 0] -> ", predictions[0], " (expected ~0)");
    writeln("    [0, 1] -> ", predictions[1], " (expected ~1)");
    writeln("    [1, 0] -> ", predictions[2], " (expected ~1)");
    writeln("    [1, 1] -> ", predictions[3], " (expected ~0)");
    
    // Predictions should be roughly correct (within 0.3 of target)
    abs(predictions[0] - 0.0f).should.be.lessThan(0.3f);
    abs(predictions[1] - 1.0f).should.be.lessThan(0.3f);
    abs(predictions[2] - 1.0f).should.be.lessThan(0.3f);
    abs(predictions[3] - 0.0f).should.be.lessThan(0.3f);
    
    // Cleanup
    builder.free(x);
    builder.free(y);
    builder.free(w1);
    builder.free(w2);
    builder.free(h1);
    builder.free(a1);
    builder.free(pred);
    builder.free(diff);
    builder.free(loss);
    builder.free(grad_w1);
    builder.free(grad_w2);
    builder.free(grad_pred);
    builder.free(grad_a1);
    builder.free(grad_h1);
    builder.free(temp1);
    builder.free(temp2);
    builder.free(temp3);
}
