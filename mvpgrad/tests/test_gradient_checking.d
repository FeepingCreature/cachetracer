/**
 * Numerical gradient checking tests.
 * Verifies that analytical gradients match numerical gradients.
 */
module test_gradient_checking;

import std.stdio;
import std.math : abs;
import dshould;
import backend;
import builder;
import symbolic;
import evaluator;
import opgraph;

/**
 * Evaluate loss function at a given parameter value.
 */
private float evalLoss(Backend backend, ParameterNode param, OpNode loss, size_t paramIdx, float value)
{
    auto data = cast(float[])backend.download(param.data.buffer, param.data.totalSize() * float.sizeof);
    float original = data[paramIdx];
    
    data[paramIdx] = value;
    backend.upload(param.data.buffer, cast(const ubyte[])data);
    
    auto eval = new Evaluator(backend, loss);
    auto lossView = eval.materialize();
    auto lossData = cast(float[])backend.download(lossView.buffer, lossView.totalSize() * float.sizeof);
    
    float totalLoss = 0.0f;
    foreach (l; lossData) totalLoss += l;
    
    // Restore original value
    data[paramIdx] = original;
    backend.upload(param.data.buffer, cast(const ubyte[])data);
    
    return totalLoss;
}

/**
 * Compute numerical gradient using Richardson extrapolation.
 * 
 * Uses adaptive step sizes and Richardson extrapolation to achieve
 * high accuracy (~1e-8 relative error for smooth functions).
 * 
 * Algorithm:
 * 1. Compute central differences at h, h/2, h/4, h/8, h/16
 * 2. Build Romberg table to extrapolate to h→0
 * 3. Each level eliminates one more error term
 * 
 * Params:
 *   backend = Backend to use
 *   param = Parameter to compute gradient for
 *   loss = Loss node
 *   paramIdx = Index of parameter element to perturb
 * 
 * Returns: Numerical gradient at paramIdx
 */
float numericalGradient(Backend backend, ParameterNode param, OpNode loss, size_t paramIdx)
{
    import std.math : abs, fmax;
    
    // Get original value
    auto data = cast(float[])backend.download(param.data.buffer, param.data.totalSize() * float.sizeof);
    float x = data[paramIdx];
    
    // Adaptive initial step size: h = cbrt(machine_epsilon) * max(1, |x|)
    // For float: machine_epsilon ≈ 1.19e-7, cbrt ≈ 4.9e-3
    float h0 = 5e-3f * fmax(1.0f, abs(x));
    
    // Number of Richardson extrapolation levels
    // More levels = better accuracy but also more floating-point error
    enum int numLevels = 5;
    
    // Romberg table: R[i][j] where i is step size level, j is extrapolation order
    float[numLevels][numLevels] R;
    
    // Compute central differences at h, h/2, h/4, h/8, h/16
    foreach (i; 0 .. numLevels)
    {
        float h = h0 / (1 << i);  // h0, h0/2, h0/4, h0/8, h0/16
        
        // Two-point central difference: [f(x+h) - f(x-h)] / (2h)
        float fPlus = evalLoss(backend, param, loss, paramIdx, x + h);
        float fMinus = evalLoss(backend, param, loss, paramIdx, x - h);
        
        R[i][0] = (fPlus - fMinus) / (2.0f * h);
    }
    
    // Richardson extrapolation: eliminate error terms
    // R[i][j] = (4^j * R[i][j-1] - R[i-1][j-1]) / (4^j - 1)
    foreach (j; 1 .. numLevels)
    {
        float fourPowJ = 1 << (2 * j);  // 4^j = 2^(2j)
        
        foreach (i; j .. numLevels)
        {
            R[i][j] = (fourPowJ * R[i][j-1] - R[i-1][j-1]) / (fourPowJ - 1.0f);
        }
    }
    
    // Return most accurate estimate (bottom-right of table)
    return R[numLevels-1][numLevels-1];
}

// Helper to create backend by name
Backend createBackendForGradCheck(string name)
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
    @("Gradient checking - Add with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create simple graph: loss = (a + b)^2
        auto a = TestParam.create(backend, 3);  // [1, 2, 3]
        auto b = TestParam.create(backend, 3, [4.0f, 5.0f, 6.0f]);

        // Build graph: (a + b)^2
        auto sum = new AddNode();
        sum.inputs = [a.node, b.node];
        auto square = new MulNode();
        square.inputs = [sum, sum];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients
        foreach (i; 0 .. 3)
        {
            float numGradA = numericalGradient(backend, a.node, square, i);
            float numGradB = numericalGradient(backend, b.node, square, i);

            auto aGrad = a.downloadGrad(backend);
            auto bGrad = b.downloadGrad(backend);

            aGrad[i].should.be.approximately(numGradA, error=0.05);
            bGrad[i].should.be.approximately(numGradB, error=0.05);
        }
    
        a.cleanup(backend);
        b.cleanup(backend);
    }

    @("Gradient checking - Mul with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = (a * b)^2
        auto a = TestParam.create(backend, 3);  // [1, 2, 3]
        auto b = TestParam.create(backend, 3, [4.0f, 5.0f, 6.0f]);

        // Build graph: (a * b)^2
        auto prod = new MulNode();
        prod.inputs = [a.node, b.node];
        auto square = new MulNode();
        square.inputs = [prod, prod];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients
        foreach (i; 0 .. 3)
        {
            float numGradA = numericalGradient(backend, a.node, square, i);
            float numGradB = numericalGradient(backend, b.node, square, i);

            auto aGrad = a.downloadGrad(backend);
            auto bGrad = b.downloadGrad(backend);

            aGrad[i].should.be.approximately(numGradA, error=0.1);
            bGrad[i].should.be.approximately(numGradB, error=0.1);
        }
    
        a.cleanup(backend);
        b.cleanup(backend);
    }

    @("Gradient checking - Exp with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = exp(a)^2
        auto a = TestParam.create(backend, 3, [0.1f, 0.2f, 0.3f]);

        // Build graph: exp(a)^2
        auto expNode = new ExpNode();
        expNode.inputs = [a.node];
        auto square = new MulNode();
        square.inputs = [expNode, expNode];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients
        foreach (i; 0 .. 3)
        {
            float numGrad = numericalGradient(backend, a.node, square, i);
            auto aGrad = a.downloadGrad(backend);
            aGrad[i].should.be.approximately(numGrad, error=0.01);
        }
        a.cleanup(backend);
    }

    @("Gradient checking - Log with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = log(a)^2
        auto a = TestParam.create(backend, 3, [1.5f, 2.0f, 2.5f]);

        // Build graph: log(a)^2
        auto logNode = new LogNode();
        logNode.inputs = [a.node];
        auto square = new MulNode();
        square.inputs = [logNode, logNode];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients
        foreach (i; 0 .. 3)
        {
            float numGrad = numericalGradient(backend, a.node, square, i);
            auto aGrad = a.downloadGrad(backend);
            aGrad[i].should.be.approximately(numGrad, error=0.01);
        }
    
        a.cleanup(backend);
    }

    @("Gradient checking - Relu with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = relu(a)^2
        auto a = TestParam.create(backend, 5, [-2.0f, -0.5f, 0.0f, 0.5f, 2.0f]);

        // Build graph: relu(a)^2
        auto reluNode = new ReluNode();
        reluNode.inputs = [a.node];
        auto square = new MulNode();
        square.inputs = [reluNode, reluNode];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients (skip exactly zero - discontinuous)
        foreach (i; [0, 1, 3, 4])
        {
            float numGrad = numericalGradient(backend, a.node, square, i);
            auto aGrad = a.downloadGrad(backend);
            aGrad[i].should.be.approximately(numGrad, error=0.01);
        }
    
        a.cleanup(backend);
    }

    @("Gradient checking - Broadcast with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
        
        // Create graph: loss = broadcast(a, axis=0, size=3)^2
        // a: [2] -> broadcast to [3, 2] -> square
        auto aBuffer = backend.allocate(2 * float.sizeof);
        auto aGradBuffer = backend.allocate(2 * float.sizeof);
        auto aView = TensorView(aBuffer, [2UL].idup, [1UL].idup, 0, float.sizeof);
        auto aGradView = TensorView(aGradBuffer, [2UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(aBuffer, [1.5f, 2.5f]);
        backend.zero(aGradView);
        auto a = new ParameterNode(aView, aGradView);
        
        // Build graph: broadcast(a)^2
        auto broadcast = new BroadcastNode(0, 3);  // [2] -> [3, 2]
        broadcast.inputs = [a];
        auto square = new MulNode();
        square.inputs = [broadcast, broadcast];
        
        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();
        
        auto aGrad = cast(float[])backend.download(aGradBuffer, 2 * float.sizeof);
        
        // Check numerical gradients
        foreach (i; 0 .. 2)
        {
            float numGrad = numericalGradient(backend, a, square, i);
            aGrad[i].should.be.approximately(numGrad, error=0.1);
        }
        
        backend.free(aBuffer);
        backend.free(aGradBuffer);
    }

    @("Gradient checking - MatMul with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = (a @ b)^2
        // a: 2x3, b: 3x2
        auto aBuffer = backend.allocate(6 * float.sizeof);
        auto aGradBuffer = backend.allocate(6 * float.sizeof);
        auto aView = TensorView(aBuffer, [2UL, 3UL].idup, [3UL, 1UL].idup, 0, float.sizeof);
        auto aGradView = TensorView(aGradBuffer, [2UL, 3UL].idup, [3UL, 1UL].idup, 0, float.sizeof);
        backend.uploadFloats(aBuffer, canonicalData(6));  // [1, 2, 3, 4, 5, 6]
        backend.zero(aGradView);
        auto a = new ParameterNode(aView, aGradView);

        auto bBuffer = backend.allocate(6 * float.sizeof);
        auto bGradBuffer = backend.allocate(6 * float.sizeof);
        auto bView = TensorView(bBuffer, [3UL, 2UL].idup, [2UL, 1UL].idup, 0, float.sizeof);
        auto bGradView = TensorView(bGradBuffer, [3UL, 2UL].idup, [2UL, 1UL].idup, 0, float.sizeof);
        backend.uploadFloats(bBuffer, [0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f]);
        backend.zero(bGradView);
        auto b = new ParameterNode(bView, bGradView);

        // Build graph: (a @ b)^2
        auto matmul = new MatMulNode();
        matmul.inputs = [a, b];
        auto square = new MulNode();
        square.inputs = [matmul, matmul];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        auto aGrad = cast(float[])backend.download(aGradBuffer, 6 * float.sizeof);
        auto bGrad = cast(float[])backend.download(bGradBuffer, 6 * float.sizeof);

        // Check numerical gradients
        foreach (i; 0 .. 6)
        {
            float numGradA = numericalGradient(backend, a, square, i);
            float numGradB = numericalGradient(backend, b, square, i);

            aGrad[i].should.be.approximately(numGradA, error=0.2);
            bGrad[i].should.be.approximately(numGradB, error=0.2);
        }
    }

    @("Gradient checking - Sin with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = sin(a)^2
        auto a = TestParam.create(backend, 3, [0.5f, 1.0f, 1.5f]);

        // Build graph: sin(a)^2
        auto sinNode = new SinNode();
        sinNode.inputs = [a.node];
        auto square = new MulNode();
        square.inputs = [sinNode, sinNode];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients
        foreach (i; 0 .. 3)
        {
            float numGrad = numericalGradient(backend, a.node, square, i);
            auto aGrad = a.downloadGrad(backend);
            aGrad[i].should.be.approximately(numGrad, error=0.2);
        }
        a.cleanup(backend);
    }

    @("Gradient checking - Cos with " ~ backendName ~ " backend")
    unittest
    {
        import test_helpers;
        
        scope backend = createBackendForGradCheck(backendName);
    
        // Create graph: loss = cos(a)^2
        auto a = TestParam.create(backend, 3, [0.5f, 1.0f, 1.5f]);

        // Build graph: cos(a)^2
        auto cosNode = new CosNode();
        cosNode.inputs = [a.node];
        auto square = new MulNode();
        square.inputs = [cosNode, cosNode];

        // Compute analytical gradients
        auto eval = new Evaluator(backend, square);
        eval.materialize();
        eval.backward();

        // Check numerical gradients
        foreach (i; 0 .. 3)
        {
            float numGrad = numericalGradient(backend, a.node, square, i);
            auto aGrad = a.downloadGrad(backend);
            aGrad[i].should.be.approximately(numGrad, error=0.01);
        }
        a.cleanup(backend);
    }
}
