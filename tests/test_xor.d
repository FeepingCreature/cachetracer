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

// Helper to create backend by name
Backend createBackendForXOR(string name)
{
    if (name == "CPU")
    {
        return new CPUBackend();
    }
    else if (name == "GL")
    {
        import glbackend;
        return new GLBackend();
    }
    assert(false, "Unknown backend: " ~ name);
}

static foreach (backendName; ["CPU", "GL"])
{
    @("XOR training with TypedBuilder and " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackendForXOR(backendName);
        auto builder = TypedBuilder(backend);

        // XOR dataset: 4 samples, 2 inputs, 1 output
        // [0, 0] -> 0
        // [0, 1] -> 1
        // [1, 0] -> 1
        // [1, 1] -> 0

        // Create input data (doesn't need gradients)
        enum v4 = value(4);
        enum v2 = value(2);
        enum v1 = value(1);
        auto x = builder.parameter!(float, v4, v2)([4, 2], false);
        builder.upload(x, [
            0.0f, 0.0f,
            0.0f, 1.0f,
            1.0f, 0.0f,
            1.0f, 1.0f
        ]);

        // Create target data (doesn't need gradients)
        auto y = builder.parameter!(float, v4, v1)([4, 1], false);
        builder.upload(y, [0.0f, 1.0f, 1.0f, 0.0f]);

        // Create trainable weights
        // Hidden layer: 2 -> 4
        auto w1 = builder.parameter!(float, v2, v4)([2, 4], true);
        builder.upload(w1, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);

        // Output layer: 4 -> 1
        auto w2 = builder.parameter!(float, v4, v1)([4, 1], true);
        builder.upload(w2, [0.3f, -0.5f, 0.4f, -0.2f]);

        // Build computation graph: (x @ w1) -> relu -> (@ w2) -> (- y) -> (^2)
        auto h1 = builder.matmul(x, w1);        // (4, 2) @ (2, 4) -> (4, 4)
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
        foreach (epoch; 0 .. 10000)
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

        // This should be easy
        finalLoss.should.be.approximately(0.0, error=1e-4);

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

        predictions[0].should.be.approximately(0.0f, error=1e-4);
        predictions[1].should.be.approximately(1.0f, error=1e-4);
        predictions[2].should.be.approximately(1.0f, error=1e-4);
        predictions[3].should.be.approximately(0.0f, error=1e-4);
    }
}
