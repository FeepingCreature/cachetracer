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
import evaluator;
import optimizer;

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
    
    // Create input data (doesn't need gradients)
    auto x = builder.parameter!(float, value!4, value!2)([4, 2], false);
    builder.upload(x, [
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    ]);
    
    // Create target data (doesn't need gradients)
    auto y = builder.parameter!(float, value!4, value!1)([4, 1], false);
    builder.upload(y, [0.0f, 1.0f, 1.0f, 0.0f]);
    
    // Create trainable weights
    // Hidden layer: 2 -> 4
    auto w1 = builder.parameter!(float, value!2, value!4)([2, 4], true);
    builder.upload(w1, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);
    
    // Output layer: 4 -> 1
    auto w2 = builder.parameter!(float, value!4, value!1)([4, 1], true);
    builder.upload(w2, [0.3f, -0.5f, 0.4f, -0.2f]);
    
    // Build computation graph: (x @ w1) -> relu -> (@ w2) -> (- y) -> (^2)
    pragma(msg, x.shape, " @ ", w1.shape);
    
    // Try explicit instantiation to debug
    alias M = typeof(value!4);
    alias K = typeof(value!2);
    alias N = typeof(value!4);
    pragma(msg, "M = ", M.stringof);
    pragma(msg, "K = ", K.stringof);
    pragma(msg, "N = ", N.stringof);
    
    auto h1 = builder.matmul!(float, M, K, N)(x, w1);        // (4, 2) @ (2, 4) -> (4, 4)
    auto a1 = builder.relu(h1);             // (4, 4)
    auto pred = builder.matmul(a1, w2);     // (4, 4) @ (4, 1) -> (4, 1)
    auto diff = builder.sub(pred, y);       // (4, 1) - (4, 1) -> (4, 1)
    auto loss = builder.mul(diff, diff);    // (4, 1) * (4, 1) -> (4, 1) (element-wise square)
    
    // Create evaluator and optimizer
    auto eval = new Evaluator(backend, loss.node);
    auto sgd = new SGD(backend, 0.1f);
    auto params = [w1.node, w2.node];
    
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    
    // Training loop
    foreach (epoch; 0 .. 1000)
    {
        // Forward pass
        auto lossView = eval.materialize();
        auto lossData = cast(float[])backend.download(lossView.buffer, lossView.totalSize() * float.sizeof);
        float totalLoss = 0.0f;
        foreach (l; lossData)
            totalLoss += l;
        
        if (epoch == 0)
            initialLoss = totalLoss;
        if (epoch == 999)
            finalLoss = totalLoss;
        
        // Backward pass
        eval.backward();
        
        // Update weights
        sgd.step(params);
        sgd.zeroGrad(params);
    }
    
    writeln("XOR Training (TypedBuilder):");
    writeln("  Initial loss: ", initialLoss);
    writeln("  Final loss: ", finalLoss);
    
    // Loss should decrease significantly
    (finalLoss < initialLoss * 0.1).should.be(true);
    
    // Test final predictions - need to rebuild graph without loss
    auto h1_test = builder.matmul(x, w1);
    auto a1_test = builder.relu(h1_test);
    auto pred_test = builder.matmul(a1_test, w2);
    
    auto eval_test = new Evaluator(backend, pred_test.node);
    auto predView = eval_test.materialize();
    auto predictions = cast(float[])backend.download(predView.buffer, 4 * float.sizeof);
    
    writeln("  Predictions:");
    writeln("    [0, 0] -> ", predictions[0], " (expected ~0)");
    writeln("    [0, 1] -> ", predictions[1], " (expected ~1)");
    writeln("    [1, 0] -> ", predictions[2], " (expected ~1)");
    writeln("    [1, 1] -> ", predictions[3], " (expected ~0)");
    
    // Predictions should be roughly correct (within 0.3 of target)
    predictions[0].should.be.approximately(0.0f, error=0.3f);
    predictions[1].should.be.approximately(1.0f, error=0.3f);
    predictions[2].should.be.approximately(1.0f, error=0.3f);
    predictions[3].should.be.approximately(0.0f, error=0.3f);
}
