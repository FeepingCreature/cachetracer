/**
 * Stress tests for TinyGrad-D.
 * Tests edge cases, large networks, and extreme values.
 */
module test_stress;

import std.stdio;
import std.math : abs, isNaN, isInfinity;
import dshould;
import backend;
import builder;
import symbolic;
import evaluator;
import optimizer;
import opgraph;

@("Stress test - Large network (10 layers)")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Build a deep network: 10 layers of 2->4->2->4->...->1
    enum v4 = value(4);
    enum v2 = value(2);
    enum v1 = value(1);
    
    auto x = builder.parameter!(float, v4, v2)([4, 2], false);
    builder.upload(x, [0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f]);
    
    auto y = builder.parameter!(float, v4, v1)([4, 1], false);
    builder.upload(y, [0.0f, 1.0f, 1.0f, 0.0f]);
    
    // Create 10 weight matrices
    auto w1 = builder.parameter!(float, v2, v4)([2, 4], true);
    auto w2 = builder.parameter!(float, v4, v2)([4, 2], true);
    auto w3 = builder.parameter!(float, v2, v4)([2, 4], true);
    auto w4 = builder.parameter!(float, v4, v2)([4, 2], true);
    auto w5 = builder.parameter!(float, v2, v4)([2, 4], true);
    auto w6 = builder.parameter!(float, v4, v2)([4, 2], true);
    auto w7 = builder.parameter!(float, v2, v4)([2, 4], true);
    auto w8 = builder.parameter!(float, v4, v2)([4, 2], true);
    auto w9 = builder.parameter!(float, v2, v4)([2, 4], true);
    auto w10 = builder.parameter!(float, v4, v1)([4, 1], true);
    
    // Initialize weights randomly (small values)
    builder.upload(w1, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w2, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w3, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w4, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w5, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w6, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w7, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w8, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w9, [0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f, 0.1f, -0.1f]);
    builder.upload(w10, [0.1f, -0.1f, 0.1f, -0.1f]);
    
    // Build deep network
    auto h1 = builder.relu(builder.matmul(x, w1));
    auto h2 = builder.relu(builder.matmul(h1, w2));
    auto h3 = builder.relu(builder.matmul(h2, w3));
    auto h4 = builder.relu(builder.matmul(h3, w4));
    auto h5 = builder.relu(builder.matmul(h4, w5));
    auto h6 = builder.relu(builder.matmul(h5, w6));
    auto h7 = builder.relu(builder.matmul(h6, w7));
    auto h8 = builder.relu(builder.matmul(h7, w8));
    auto h9 = builder.relu(builder.matmul(h8, w9));
    auto pred = builder.matmul(h9, w10);
    
    auto diff = builder.sub(pred, y);
    auto loss = builder.mul(diff, diff);
    
    // Create evaluator and optimizer
    auto eval = new Evaluator(backend, loss.node);
    auto sgd = new SGD(backend, 0.01f);
    auto params = [w1.node, w2.node, w3.node, w4.node, w5.node, 
                   w6.node, w7.node, w8.node, w9.node, w10.node];
    
    // Train for a few iterations (just verify it doesn't crash)
    foreach (epoch; 0 .. 10)
    {
        auto lossView = eval.materialize();
        auto lossData = cast(float[])backend.download(lossView.buffer, lossView.totalSize() * float.sizeof);
        
        // Check for NaN/Inf
        foreach (l; lossData)
        {
            assert(!isNaN(l), "Loss is NaN");
            assert(!isInfinity(l), "Loss is infinite");
        }
        
        eval.backward();
        sgd.step(params);
        sgd.zeroGrad(params);
    }
    
    writeln("Deep network (10 layers) trained successfully!");
}

@("Stress test - Batch size 1")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // XOR with batch size 1
    enum v1 = value(1);
    enum v2 = value(2);
    enum v4 = value(4);
    
    auto x = builder.parameter!(float, v1, v2)([1, 2], false);
    auto y = builder.parameter!(float, v1, v1)([1, 1], false);
    auto w1 = builder.parameter!(float, v2, v4)([2, 4], true);
    auto w2 = builder.parameter!(float, v4, v1)([4, 1], true);
    
    builder.upload(x, [0.0f, 0.0f]);
    builder.upload(y, [0.0f]);
    builder.upload(w1, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);
    builder.upload(w2, [0.3f, -0.5f, 0.4f, -0.2f]);
    
    auto h1 = builder.relu(builder.matmul(x, w1));
    auto pred = builder.matmul(h1, w2);
    auto diff = builder.sub(pred, y);
    auto loss = builder.mul(diff, diff);
    
    auto eval = new Evaluator(backend, loss.node);
    auto sgd = new SGD(backend, 0.1f);
    
    // Train for a few iterations
    foreach (epoch; 0 .. 100)
    {
        eval.materialize();
        eval.backward();
        sgd.step([w1.node, w2.node]);
        sgd.zeroGrad([w1.node, w2.node]);
    }
    
    writeln("Batch size 1 training successful!");
}

@("Stress test - Gradient accumulation")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Simple network with gradient accumulation
    enum v2 = value(2);
    enum v1 = value(1);
    
    auto x = builder.parameter!(float, v1, v2)([1, 2], false);
    auto y = builder.parameter!(float, v1, v1)([1, 1], false);
    auto w = builder.parameter!(float, v2, v1)([2, 1], true);
    
    builder.upload(w, [0.5f, -0.3f]);
    
    auto pred = builder.matmul(x, w);
    auto diff = builder.sub(pred, y);
    auto loss = builder.mul(diff, diff);
    
    auto eval = new Evaluator(backend, loss.node);
    auto sgd = new SGD(backend, 0.1f);
    
    // Accumulate gradients over 3 samples
    builder.upload(x, [1.0f, 0.0f]);
    builder.upload(y, [1.0f]);
    eval.materialize();
    eval.backward();
    
    builder.upload(x, [0.0f, 1.0f]);
    builder.upload(y, [0.0f]);
    eval.materialize();
    eval.backward();
    
    builder.upload(x, [1.0f, 1.0f]);
    builder.upload(y, [1.0f]);
    eval.materialize();
    eval.backward();
    
    // Now update with accumulated gradients
    auto gradData = cast(float[])backend.download(w.node.grad.buffer, 2 * float.sizeof);
    
    // Gradients should be non-zero (accumulated from 3 samples)
    assert(abs(gradData[0]) > 0.0f, "Gradient should be accumulated");
    assert(abs(gradData[1]) > 0.0f, "Gradient should be accumulated");
    
    sgd.step([w.node]);
    sgd.zeroGrad([w.node]);
    
    // After zeroing, gradients should be zero
    gradData = cast(float[])backend.download(w.node.grad.buffer, 2 * float.sizeof);
    gradData[0].should.be(0.0f);
    gradData[1].should.be(0.0f);
    
    writeln("Gradient accumulation test passed!");
}

@("Stress test - Very small values")
unittest
{
    auto backend = new CPUBackend();
    
    // Test with very small values (near underflow)
    auto aBuffer = backend.allocate(3 * float.sizeof);
    auto aGradBuffer = backend.allocate(3 * float.sizeof);
    auto aView = TensorView(aBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    auto aGradView = TensorView(aGradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    backend.uploadFloats(aBuffer, [1e-20f, 1e-30f, 1e-38f]);
    backend.zero(aGradView);
    auto a = new ParameterNode(aView, aGradView);
    
    auto square = new MulNode();
    square.inputs = [a, a];
    
    auto eval = new Evaluator(backend, square);
    auto result = eval.materialize();
    auto resultData = cast(float[])backend.download(result.buffer, 3 * float.sizeof);
    
    // Should not be NaN or Inf
    foreach (r; resultData)
    {
        assert(!isNaN(r), "Result is NaN");
        assert(!isInfinity(r), "Result is infinite");
    }
    
    eval.backward();
    auto gradData = cast(float[])backend.download(aGradBuffer, 3 * float.sizeof);
    
    // Gradients should not be NaN or Inf
    foreach (g; gradData)
    {
        assert(!isNaN(g), "Gradient is NaN");
        assert(!isInfinity(g), "Gradient is infinite");
    }
    
    writeln("Very small values test passed!");
}

@("Stress test - Large values")
unittest
{
    auto backend = new CPUBackend();
    
    // Test with large values (but not overflow)
    auto aBuffer = backend.allocate(3 * float.sizeof);
    auto aGradBuffer = backend.allocate(3 * float.sizeof);
    auto aView = TensorView(aBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    auto aGradView = TensorView(aGradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    backend.uploadFloats(aBuffer, [1e10f, 1e15f, 1e20f]);
    backend.zero(aGradView);
    auto a = new ParameterNode(aView, aGradView);
    
    // Use sqrt to avoid overflow in square
    auto sqrtNode = new SqrtNode();
    sqrtNode.inputs = [a];
    
    auto eval = new Evaluator(backend, sqrtNode);
    auto result = eval.materialize();
    auto resultData = cast(float[])backend.download(result.buffer, 3 * float.sizeof);
    
    // Should not be NaN or Inf
    foreach (r; resultData)
    {
        assert(!isNaN(r), "Result is NaN");
        assert(!isInfinity(r), "Result is infinite");
    }
    
    eval.backward();
    auto gradData = cast(float[])backend.download(aGradBuffer, 3 * float.sizeof);
    
    // Gradients should not be NaN or Inf
    foreach (g; gradData)
    {
        assert(!isNaN(g), "Gradient is NaN");
        assert(!isInfinity(g), "Gradient is infinite");
    }
    
    writeln("Large values test passed!");
}

@("Stress test - Zero gradients")
unittest
{
    auto backend = new CPUBackend();
    
    // Test case where gradients should be exactly zero
    auto aBuffer = backend.allocate(3 * float.sizeof);
    auto aGradBuffer = backend.allocate(3 * float.sizeof);
    auto aView = TensorView(aBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    auto aGradView = TensorView(aGradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
    backend.uploadFloats(aBuffer, [-1.0f, 0.0f, 1.0f]);
    backend.zero(aGradView);
    auto a = new ParameterNode(aView, aGradView);
    
    // relu(-1) = 0, relu(0) = 0, relu(1) = 1
    // Gradient should be [0, 0, 1]
    auto reluNode = new ReluNode();
    reluNode.inputs = [a];
    
    auto eval = new Evaluator(backend, reluNode);
    eval.materialize();
    eval.backward();
    
    auto gradData = cast(float[])backend.download(aGradBuffer, 3 * float.sizeof);
    gradData[0].should.be(0.0f);
    gradData[1].should.be(0.0f);
    gradData[2].should.be(1.0f);
    
    writeln("Zero gradients test passed!");
}
