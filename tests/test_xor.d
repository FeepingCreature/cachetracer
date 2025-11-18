/**
 * XOR training test - end-to-end integration test.
 */
module test_xor;

import std.stdio;
import std.math : abs;
import dshould;
import backend;
import opgraph;
import evaluator;
import optimizer;

@("XOR training")
unittest
{
    auto backend = new CPUBackend();
    
    // XOR dataset: 4 samples, 2 inputs, 1 output
    // [0, 0] -> 0
    // [0, 1] -> 1
    // [1, 0] -> 1
    // [1, 1] -> 0
    float[] xData = [
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    ];
    float[] yData = [0.0f, 1.0f, 1.0f, 0.0f];
    
    // Create input buffer
    auto xBuffer = backend.allocate(8 * float.sizeof);
    auto xView = TensorView(xBuffer, [4UL, 2UL].idup, [2UL, 1UL].idup, 0, float.sizeof);
    backend.uploadFloats(xBuffer, xData);
    // Create input node (doesn't require gradients)
    auto xGradBuffer = backend.allocate(8 * float.sizeof);
    auto xGradView = TensorView(xGradBuffer, [4UL, 2UL].idup, [2UL, 1UL].idup, 0, float.sizeof);
    backend.zero(xGradView);
    auto xNode = new ParameterNode(xView, xGradView, false);  // requiresGrad = false
    
    // Create target buffer (doesn't require gradients)
    auto yBuffer = backend.allocate(4 * float.sizeof);
    auto yView = TensorView(yBuffer, [4UL, 1UL].idup, [1UL, 1UL].idup, 0, float.sizeof);
    backend.uploadFloats(yBuffer, yData);
    auto yGradBuffer = backend.allocate(4 * float.sizeof);
    auto yGradView = TensorView(yGradBuffer, [4UL, 1UL].idup, [1UL, 1UL].idup, 0, float.sizeof);
    backend.zero(yGradView);
    auto yNode = new ParameterNode(yView, yGradView, false);  // requiresGrad = false
    
    // Create network parameters
    // Hidden layer: 2 -> 4
    auto w1Buffer = backend.allocate(8 * float.sizeof);
    auto w1GradBuffer = backend.allocate(8 * float.sizeof);
    auto w1View = TensorView(w1Buffer, [2UL, 4UL].idup, [4UL, 1UL].idup, 0, float.sizeof);
    auto w1GradView = TensorView(w1GradBuffer, [2UL, 4UL].idup, [4UL, 1UL].idup, 0, float.sizeof);
    // Initialize with small random values (simplified - just use fixed values)
    backend.uploadFloats(w1Buffer, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);
    backend.zero(w1GradView);
    auto w1 = new ParameterNode(w1View, w1GradView, true);  // requiresGrad = true
    
    // Output layer: 4 -> 1
    auto w2Buffer = backend.allocate(4 * float.sizeof);
    auto w2GradBuffer = backend.allocate(4 * float.sizeof);
    auto w2View = TensorView(w2Buffer, [4UL, 1UL].idup, [1UL, 1UL].idup, 0, float.sizeof);
    auto w2GradView = TensorView(w2GradBuffer, [4UL, 1UL].idup, [1UL, 1UL].idup, 0, float.sizeof);
    backend.uploadFloats(w2Buffer, [0.3f, -0.5f, 0.4f, -0.2f]);
    backend.zero(w2GradView);
    auto w2 = new ParameterNode(w2View, w2GradView, true);  // requiresGrad = true
    
    // Build network: x @ w1 -> relu -> @ w2
    auto h1Node = new MatMulNode();
    h1Node.inputs = [xNode, w1];
    
    auto a1Node = new ReluNode();
    a1Node.inputs = [h1Node];
    
    auto outNode = new MatMulNode();
    outNode.inputs = [a1Node, w2];
    
    // Loss: (pred - target)^2
    auto diffNode = new SubNode();
    diffNode.inputs = [outNode, yNode];
    
    auto lossNode = new MulNode();
    lossNode.inputs = [diffNode, diffNode];
    
    // Create evaluator and optimizer
    auto evaluator = new Evaluator(backend, lossNode);
    auto sgd = new SGD(backend, 0.1f);
    auto params = [w1, w2];
    
    // Training loop
    float initialLoss = 0.0f;
    float finalLoss = 0.0f;
    
    foreach (epoch; 0 .. 1000)
    {
        // Forward
        auto lossView = evaluator.materialize();
        auto lossData = cast(float[])backend.download(lossView.buffer, lossView.totalSize() * float.sizeof);
        float totalLoss = 0.0f;
        foreach (l; lossData)
            totalLoss += l;
        
        if (epoch == 0)
            initialLoss = totalLoss;
        if (epoch == 999)
            finalLoss = totalLoss;
        
        // Backward
        evaluator.backward();
        
        // Update
        sgd.step(params);
        sgd.zeroGrad(params);
    }
    
    writeln("XOR Training:");
    writeln("  Initial loss: ", initialLoss);
    writeln("  Final loss: ", finalLoss);
    
    // Loss should decrease significantly
    (finalLoss < initialLoss * 0.1).should.be(true);
    
    // Test predictions
    auto predView = evaluator.materialize();
    auto predictions = cast(float[])backend.download(predView.buffer, 4 * float.sizeof);
    
    writeln("  Predictions:");
    writeln("    [0, 0] -> ", predictions[0], " (expected ~0)");
    writeln("    [0, 1] -> ", predictions[1], " (expected ~1)");
    writeln("    [1, 0] -> ", predictions[2], " (expected ~1)");
    writeln("    [1, 1] -> ", predictions[3], " (expected ~0)");
    
    // Predictions should be roughly correct (within 0.3 of target)
    predictions[0].should.be.approximately(0.0f, error=0.3);
    predictions[1].should.be.approximately(1.0f, error=0.3);
    predictions[2].should.be.approximately(1.0f, error=0.3);
    predictions[3].should.be.approximately(0.0f, error=0.3);
    
    // Cleanup
    backend.free(xBuffer);
    backend.free(xGradBuffer);
    backend.free(yBuffer);
    backend.free(yGradBuffer);
    backend.free(w1Buffer);
    backend.free(w1GradBuffer);
    backend.free(w2Buffer);
    backend.free(w2GradBuffer);
}
