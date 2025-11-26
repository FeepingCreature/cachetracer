/**
 * Unit tests for individual OpGraph nodes.
 * Tests run against both CPU and GL backends.
 */
module test_opgraph_nodes;

import std.stdio;
import dshould;
import backend;
import opgraph;
import test_helpers;

// Helper to create backend by name
Backend createBackend(string name)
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
    @("ParameterNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        auto param = TestParam.create(backend, 10, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f]);
        auto output = TestOutput.create(backend, 10);
        
        param.node.forward(backend, output.view, []);
        
        auto result = output.download(backend);
        result[0].should.be(1.0f);
        result[9].should.be(10.0f);
        
        param.cleanup(backend);
        output.cleanup(backend);
    }

    @("AddNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        auto a = TestParam.create(backend, 5, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
        auto b = TestParam.create(backend, 5, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
        auto output = TestOutput.create(backend, 5);
        
        auto add = new AddNode();
        add.forward(backend, output.view, [a.dataView, b.dataView]);
        
        auto result = output.download(backend);
        result.should.equal([11.0f, 22.0f, 33.0f, 44.0f, 55.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("MulNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        auto a = TestParam.create(backend, 5, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
        auto b = TestParam.create(backend, 5, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
        auto output = TestOutput.create(backend, 5);
        
        auto mul = new MulNode();
        mul.forward(backend, output.view, [a.dataView, b.dataView]);
        
        auto result = output.download(backend);
        result.should.equal([10.0f, 40.0f, 90.0f, 160.0f, 250.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("NegNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        testUnaryOp!NegNode(backend, 
            [1.0f, -2.0f, 3.0f, -4.0f, 5.0f],
            [-1.0f, 2.0f, -3.0f, 4.0f, -5.0f]);
    }

    @("Non-contiguous tensor operations (transposed) with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create a 2x3 matrix: [[1, 2, 3], [4, 5, 6]]
        auto a = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        
        // Transpose to get 3x2: [[1, 4], [2, 5], [3, 6]]
        auto aT = backend.permute(a.view, [1, 0]);
        // aT now has dims [3, 2] and strides [1, 3] (non-contiguous!)
        
        assert(!aT.isContiguous(), "Transposed tensor should not be contiguous");
        assert(aT.strides == [1, 3], "Transposed strides should be [1, 3]");
        
        // Create another 3x2 matrix (contiguous): [[10, 20], [30, 40], [50, 60]]
        auto b = TestTensor.create(backend, [3, 2], [10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f]);
        
        assert(b.view.isContiguous(), "b should be contiguous");
        
        // Add: aT + b
        // aT = [[1, 4], [2, 5], [3, 6]]
        // b  = [[10, 20], [30, 40], [50, 60]]
        // Expected: [[11, 24], [32, 45], [53, 66]]
        auto output = TestTensor.create(backend, [3, 2]);
        
        backend.add(output.view, aT, b.view);
        
        auto result = output.download(backend);
        
        // Result should be in row-major order: [11, 24, 32, 45, 53, 66]
        result[0].should.be.approximately(11.0f, error=1e-5);
        result[1].should.be.approximately(24.0f, error=1e-5);
        result[2].should.be.approximately(32.0f, error=1e-5);
        result[3].should.be.approximately(45.0f, error=1e-5);
        result[4].should.be.approximately(53.0f, error=1e-5);
        result[5].should.be.approximately(66.0f, error=1e-5);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("ExpNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        import std.math : exp;
        scope backend = createBackend(backendName);
        testUnaryOpApprox!ExpNode(backend,
            [0.0f, 1.0f, 2.0f],
            [exp(0.0f), exp(1.0f), exp(2.0f)]);
    }

    @("SubNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        auto a = TestParam.create(backend, 5, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
        auto b = TestParam.create(backend, 5, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
        auto output = TestOutput.create(backend, 5);
        
        auto sub = new SubNode();
        sub.forward(backend, output.view, [a.dataView, b.dataView]);
        
        auto result = output.download(backend);
        result.should.equal([9.0f, 18.0f, 27.0f, 36.0f, 45.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("DivNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        auto a = TestParam.create(backend, 5, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
        auto b = TestParam.create(backend, 5, [2.0f, 4.0f, 5.0f, 8.0f, 10.0f]);
        auto output = TestOutput.create(backend, 5);
        
        auto div = new DivNode();
        div.forward(backend, output.view, [a.dataView, b.dataView]);
        
        auto result = output.download(backend);
        result.should.equal([5.0f, 5.0f, 6.0f, 5.0f, 5.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("LogNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        testUnaryOpApprox!LogNode(backend,
            [1.0f, 2.718281828f, 7.389056099f],
            [0.0f, 1.0f, 2.0f]);
    }

    @("SqrtNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        testUnaryOp!SqrtNode(backend,
            [1.0f, 4.0f, 9.0f, 16.0f],
            [1.0f, 2.0f, 3.0f, 4.0f]);
    }

    @("SinNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        import std.math : sin, PI;
        scope backend = createBackend(backendName);
        testUnaryOpApprox!SinNode(backend,
            [0.0f, PI/6.0f, PI/4.0f, PI/2.0f],
            [sin(0.0f), sin(PI/6.0f), sin(PI/4.0f), sin(PI/2.0f)]);
    }

    @("CosNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        import std.math : cos, PI;
        scope backend = createBackend(backendName);
        testUnaryOpApprox!CosNode(backend,
            [0.0f, PI/6.0f, PI/3.0f, PI/2.0f],
            [cos(0.0f), cos(PI/6.0f), cos(PI/3.0f), cos(PI/2.0f)]);
    }

    @("ReluNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Input with mixed positive/negative values
        auto input = TestParam.create(backend, 5, [-2.0f, -1.0f, 0.0f, 1.0f, 2.0f]);
        auto output = TestOutput.create(backend, 5);
        auto gradOutput = TestOutput.create(backend, 5);
        auto gradInput = TestOutput.create(backend, 5);

        // Forward pass
        auto reluNode = new ReluNode();
        reluNode.forward(backend, output.view, [input.dataView]);

        // Output should be [0, 0, 0, 1, 2]
        auto fwdResult = output.download(backend);
        fwdResult.should.equal([0.0f, 0.0f, 0.0f, 1.0f, 2.0f]);

        // Set gradient output to all 1s
        backend.uploadFloats(gradOutput.buffer, [1.0f, 1.0f, 1.0f, 1.0f, 1.0f]);

        // Backward pass
        reluNode.backward(backend, [gradInput.view], gradOutput.view, [input.dataView]);

        // Gradient should be 0 where input <= 0, and 1 where input > 0
        auto bwdResult = gradInput.download(backend);
        bwdResult.should.equal([0.0f, 0.0f, 0.0f, 1.0f, 1.0f]);
    
        input.cleanup(backend);
        output.cleanup(backend);
        gradOutput.cleanup(backend);
        gradInput.cleanup(backend);
    }

    @("SumNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Create 2x3 input: [[1, 2, 3], [4, 5, 6]]
        auto input = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);

        // Sum along axis 0 (rows) -> output shape [3]
        // Expected: [1+4, 2+5, 3+6] = [5, 7, 9]
        auto output = TestTensor.create(backend, [3]);

        auto sumNode = new SumNode(0);
        sumNode.forward(backend, output.view, [input.view]);

        auto result = output.download(backend);
        result.should.equal([5.0f, 7.0f, 9.0f]);
    
        input.cleanup(backend);
        output.cleanup(backend);
    }

    @("SumNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Create 2x3 input
        auto input = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);

        // Gradient output shape [3] (summed along axis 0)
        auto gradOutput = TestTensor.create(backend, [3], [1.0f, 2.0f, 3.0f]);

        // Gradient input shape [2, 3]
        auto gradInput = TestTensor.create(backend, [2, 3]);

        auto sumNode = new SumNode(0);
        sumNode.backward(backend, [gradInput.view], gradOutput.view, [input.view]);

        // Gradient should broadcast: [[1, 2, 3], [1, 2, 3]]
        auto result = gradInput.download(backend);
        result.should.equal([1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f]);
    
        input.cleanup(backend);
        gradOutput.cleanup(backend);
        gradInput.cleanup(backend);
    }

    @("SumNode reduce to scalar with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Create 1D input: [1, 2, 3, 4, 5]
        auto input = TestTensor.create(backend, [5], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);

        // Sum along axis 0 -> scalar (empty shape [])
        // Expected: 1+2+3+4+5 = 15
        auto output = TestTensor.create(backend, cast(size_t[])[]);  // Scalar has empty dims

        auto sumNode = new SumNode(0);
        sumNode.forward(backend, output.view, [input.view]);

        auto result = output.download(backend);
        result.should.equal([15.0f]);
    
        input.cleanup(backend);
        output.cleanup(backend);
    }

    @("MaxNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Create 2x3 input: [[1, 5, 3], [4, 2, 6]]
        auto input = TestTensor.create(backend, [2, 3], [1.0f, 5.0f, 3.0f, 4.0f, 2.0f, 6.0f]);

        // Max along axis 0 (rows) -> output shape [3]
        // Expected: [max(1,4), max(5,2), max(3,6)] = [4, 5, 6]
        auto output = TestTensor.create(backend, [3]);

        auto maxNode = new MaxNode(0);
        maxNode.forward(backend, output.view, [input.view]);

        auto result = output.download(backend);
        result.should.equal([4.0f, 5.0f, 6.0f]);
    
        input.cleanup(backend);
        output.cleanup(backend);
    }

    @("MaxNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Create 2x3 input: [[1, 5, 3], [4, 2, 6]]
        auto input = TestTensor.create(backend, [2, 3], [1.0f, 5.0f, 3.0f, 4.0f, 2.0f, 6.0f]);

        // Forward to get output
        auto output = TestTensor.create(backend, [3]);
        auto maxNode = new MaxNode(0);
        maxNode.forward(backend, output.view, [input.view]);

        // Gradient output shape [3]
        auto gradOutput = TestTensor.create(backend, [3], [1.0f, 2.0f, 3.0f]);

        // Gradient input shape [2, 3]
        auto gradInput = TestTensor.create(backend, [2, 3]);

        maxNode.backward(backend, [gradInput.view], gradOutput.view, [input.view, output.view]);

        // Gradient should be non-zero only where input == max
        // [[0, 2, 0], [1, 0, 3]] (max positions: [4, 5, 6])
        auto result = gradInput.download(backend);
        result.should.equal([0.0f, 2.0f, 0.0f, 1.0f, 0.0f, 3.0f]);
    
        input.cleanup(backend);
        output.cleanup(backend);
        gradOutput.cleanup(backend);
        gradInput.cleanup(backend);
    }

    @("SigmoidNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        auto a = TestParam.create(backend, 5, [-2.0f, -1.0f, 0.0f, 1.0f, 2.0f]);
        auto output = TestOutput.create(backend, 5);
        
        auto sigmoidNode = new SigmoidNode();
        sigmoidNode.forward(backend, output.view, [a.dataView]);
        
        auto result = output.download(backend);
        
        // sigmoid(-2) ≈ 0.119
        // sigmoid(-1) ≈ 0.269
        // sigmoid(0) = 0.5
        // sigmoid(1) ≈ 0.731
        // sigmoid(2) ≈ 0.881
        import std.math : exp;
        result[0].should.be.approximately(1.0f / (1.0f + exp(2.0f)), error=1e-5);
        result[1].should.be.approximately(1.0f / (1.0f + exp(1.0f)), error=1e-5);
        result[2].should.be.approximately(0.5f, error=1e-5);
        result[3].should.be.approximately(1.0f / (1.0f + exp(-1.0f)), error=1e-5);
        result[4].should.be.approximately(1.0f / (1.0f + exp(-2.0f)), error=1e-5);
        
        a.cleanup(backend);
        output.cleanup(backend);
    }

    @("SigmoidNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        auto input = TestParam.create(backend, 3, [0.0f, 1.0f, -1.0f]);
        auto output = TestOutput.create(backend, 3);
        auto gradOutput = TestOutput.create(backend, 3);
        auto gradInput = TestOutput.create(backend, 3);
        
        // Forward pass
        auto sigmoidNode = new SigmoidNode();
        sigmoidNode.forward(backend, output.view, [input.dataView]);
        
        auto fwdResult = output.download(backend);
        
        // Set gradient output to all 1s
        backend.uploadFloats(gradOutput.buffer, [1.0f, 1.0f, 1.0f]);
        
        // Backward pass
        sigmoidNode.backward(backend, [gradInput.view], gradOutput.view, [output.view]);
        
        auto bwdResult = gradInput.download(backend);
        
        // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
        // For x=0: sigmoid(0) = 0.5, gradient = 0.5 * 0.5 = 0.25
        // For x=1: sigmoid(1) ≈ 0.731, gradient ≈ 0.731 * 0.269 ≈ 0.197
        // For x=-1: sigmoid(-1) ≈ 0.269, gradient ≈ 0.269 * 0.731 ≈ 0.197
        bwdResult[0].should.be.approximately(0.25f, error=1e-5);
        bwdResult[1].should.be.approximately(fwdResult[1] * (1.0f - fwdResult[1]), error=1e-5);
        bwdResult[2].should.be.approximately(fwdResult[2] * (1.0f - fwdResult[2]), error=1e-5);
        
        input.cleanup(backend);
        output.cleanup(backend);
        gradOutput.cleanup(backend);
        gradInput.cleanup(backend);
    }

    @("MatMulNode 2D forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create 2x3 @ 3x2 -> 2x2
        auto a = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        auto b = TestTensor.create(backend, [3, 2], [1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f]);
        auto output = TestTensor.create(backend, [2, 2]);
        
        backend.matmul(output.view, a.view, b.view);
        
        auto result = output.download(backend);
        
        // Expected: [[1, 2], [4, 5]]
        result[0].should.be.approximately(1.0f, error=1e-5);
        result[1].should.be.approximately(2.0f, error=1e-5);
        result[2].should.be.approximately(4.0f, error=1e-5);
        result[3].should.be.approximately(5.0f, error=1e-5);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("SliceNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create 2x4 input: [[1, 2, 3, 4], [5, 6, 7, 8]]
        auto input = TestTensor.create(backend, [2, 4], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f]);
        
        // Slice along axis 1 (columns): [:, 1:3] -> [[2, 3], [6, 7]]
        auto output = TestTensor.create(backend, [2, 2]);
        
        auto sliceNode = new SliceNode(1, 1, 2);  // axis=1, start=1, count=2
        sliceNode.forward(backend, output.view, [input.view]);
        
        auto result = output.download(backend);
        
        // Expected: [[2, 3], [6, 7]]
        result[0].should.be.approximately(2.0f, error=1e-5);
        result[1].should.be.approximately(3.0f, error=1e-5);
        result[2].should.be.approximately(6.0f, error=1e-5);
        result[3].should.be.approximately(7.0f, error=1e-5);
        
        input.cleanup(backend);
        output.cleanup(backend);
    }

    @("SliceNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create 2x4 input shape for backward
        auto input = TestTensor.create(backend, [2, 4], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f]);
        
        // Gradient output shape 2x2 (sliced region)
        auto gradOutput = TestTensor.create(backend, [2, 2], [10.0f, 20.0f, 30.0f, 40.0f]);
        
        // Gradient input shape 2x4 (full size)
        auto gradInput = TestTensor.create(backend, [2, 4]);
        
        auto sliceNode = new SliceNode(1, 1, 2);  // axis=1, start=1, count=2
        sliceNode.backward(backend, [gradInput.view], gradOutput.view, [input.view]);
        
        auto result = gradInput.download(backend);
        
        // Gradient should be zero everywhere except sliced region [:, 1:3]
        // Expected: [[0, 10, 20, 0], [0, 30, 40, 0]]
        result[0].should.be.approximately(0.0f, error=1e-5);   // [0, 0]
        result[1].should.be.approximately(10.0f, error=1e-5);  // [0, 1]
        result[2].should.be.approximately(20.0f, error=1e-5);  // [0, 2]
        result[3].should.be.approximately(0.0f, error=1e-5);   // [0, 3]
        result[4].should.be.approximately(0.0f, error=1e-5);   // [1, 0]
        result[5].should.be.approximately(30.0f, error=1e-5);  // [1, 1]
        result[6].should.be.approximately(40.0f, error=1e-5);  // [1, 2]
        result[7].should.be.approximately(0.0f, error=1e-5);   // [1, 3]
        
        input.cleanup(backend);
        gradOutput.cleanup(backend);
        gradInput.cleanup(backend);
    }

    @("SliceNode axis 0 slice with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create 3x2 input: [[1, 2], [3, 4], [5, 6]]
        auto input = TestTensor.create(backend, [3, 2], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        
        // Slice along axis 0 (rows): [1:2, :] -> [[3, 4]]
        auto output = TestTensor.create(backend, [1, 2]);
        
        auto sliceNode = new SliceNode(0, 1, 1);  // axis=0, start=1, count=1
        sliceNode.forward(backend, output.view, [input.view]);
        
        auto result = output.download(backend);
        
        // Expected: [[3, 4]]
        result[0].should.be.approximately(3.0f, error=1e-5);
        result[1].should.be.approximately(4.0f, error=1e-5);
        
        input.cleanup(backend);
        output.cleanup(backend);
    }

    @("BroadcastNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create 1D input: [1, 2, 3]
        auto input = TestTensor.create(backend, [3], [1.0f, 2.0f, 3.0f]);
        
        // Broadcast to 2x3 (insert dimension at axis 0)
        auto output = TestTensor.create(backend, [2, 3]);
        
        auto broadcastNode = new BroadcastNode(0, 2);  // axis=0, newSize=2
        broadcastNode.forward(backend, output.view, [input.view]);
        
        auto result = output.download(backend);
        
        // Expected: [[1, 2, 3], [1, 2, 3]] (input repeated along axis 0)
        result.should.equal([1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f]);
        
        input.cleanup(backend);
        output.cleanup(backend);
    }

    @("BroadcastNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create 1D input: [1, 2, 3]
        auto input = TestTensor.create(backend, [3], [1.0f, 2.0f, 3.0f]);
        
        // Gradient output shape 2x3 (broadcasted shape)
        auto gradOutput = TestTensor.create(backend, [2, 3], [10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f]);
        
        // Gradient input shape 3 (original shape)
        auto gradInput = TestTensor.create(backend, [3]);
        
        auto broadcastNode = new BroadcastNode(0, 2);
        broadcastNode.backward(backend, [gradInput.view], gradOutput.view, []);
        
        auto result = gradInput.download(backend);
        
        // Gradient should sum along broadcast axis: [10+40, 20+50, 30+60] = [50, 70, 90]
        result.should.equal([50.0f, 70.0f, 90.0f]);
        
        input.cleanup(backend);
        gradOutput.cleanup(backend);
        gradInput.cleanup(backend);
    }

    @("ConcatNode forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create two 2x3 tensors
        auto a = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        auto b = TestTensor.create(backend, [2, 1], [10.0f, 20.0f]);
        
        // Concat along axis 1 (columns): [2,3] + [2,1] -> [2,4]
        auto output = TestTensor.create(backend, [2, 4]);
        
        auto concatNode = new ConcatNode(1);
        concatNode.forward(backend, output.view, [a.view, b.view]);
        
        auto result = output.download(backend);
        
        // Expected: [[1,2,3,10], [4,5,6,20]]
        result.should.equal([1.0f, 2.0f, 3.0f, 10.0f, 4.0f, 5.0f, 6.0f, 20.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("ConcatNode backward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create two input shapes
        auto a = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        auto b = TestTensor.create(backend, [2, 1], [10.0f, 20.0f]);
        
        // Gradient output shape [2, 4] (concatenated)
        auto gradOutput = TestTensor.create(backend, [2, 4], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f]);
        
        // Gradient inputs
        auto gradA = TestTensor.create(backend, [2, 3]);
        auto gradB = TestTensor.create(backend, [2, 1]);
        
        auto concatNode = new ConcatNode(1);
        concatNode.backward(backend, [gradA.view, gradB.view], gradOutput.view, [a.view, b.view]);
        
        auto resultA = gradA.download(backend);
        auto resultB = gradB.download(backend);
        
        // grad_a should be first 3 columns: [[1,2,3], [5,6,7]]
        resultA.should.equal([1.0f, 2.0f, 3.0f, 5.0f, 6.0f, 7.0f]);
        
        // grad_b should be last column: [[4], [8]]
        resultB.should.equal([4.0f, 8.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        gradOutput.cleanup(backend);
        gradA.cleanup(backend);
        gradB.cleanup(backend);
    }

    @("ConcatNode axis 0 concat with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
        
        // Create two tensors with different first dimension
        auto a = TestTensor.create(backend, [2, 3], [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        auto b = TestTensor.create(backend, [1, 3], [10.0f, 20.0f, 30.0f]);
        
        // Concat along axis 0 (rows): [2,3] + [1,3] -> [3,3]
        auto output = TestTensor.create(backend, [3, 3]);
        
        auto concatNode = new ConcatNode(0);
        concatNode.forward(backend, output.view, [a.view, b.view]);
        
        auto result = output.download(backend);
        
        // Expected: [[1,2,3], [4,5,6], [10,20,30]]
        result.should.equal([1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 10.0f, 20.0f, 30.0f]);
        
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }

    @("MatMulNode batched forward pass with " ~ backendName ~ " backend")
    unittest
    {
        scope backend = createBackend(backendName);
    
        // Create batched inputs: (2, 3, 4) @ (2, 4, 5) -> (2, 3, 5)
        // Batch 0: [[1,2,3,4], [5,6,7,8], [9,10,11,12]] @ [[1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0]]
        // Batch 1: [[1,1,1,1], [2,2,2,2], [3,3,3,3]] @ [[1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0]]

        auto a = TestTensor.create(backend, [2, 3, 4], [
            // Batch 0
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            // Batch 1
            1.0f, 1.0f, 1.0f, 1.0f,
            2.0f, 2.0f, 2.0f, 2.0f,
            3.0f, 3.0f, 3.0f, 3.0f
        ]);

        auto b = TestTensor.create(backend, [2, 4, 5], [
            // Batch 0 - identity-like matrix (first 4 columns)
            1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
            // Batch 1 - same
            1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f, 0.0f
        ]);

        auto output = TestTensor.create(backend, [2, 3, 5]);

        auto matmulNode = new MatMulNode();
        matmulNode.forward(backend, output.view, [a.view, b.view]);

        auto result = output.download(backend);

        // Batch 0 result: first 4 columns of a, last column zeros
        result[0..5].should.equal([1.0f, 2.0f, 3.0f, 4.0f, 0.0f]);
        result[5..10].should.equal([5.0f, 6.0f, 7.0f, 8.0f, 0.0f]);
        result[10..15].should.equal([9.0f, 10.0f, 11.0f, 12.0f, 0.0f]);

        // Batch 1 result: first 4 columns of a, last column zeros
        result[15..20].should.equal([1.0f, 1.0f, 1.0f, 1.0f, 0.0f]);
        result[20..25].should.equal([2.0f, 2.0f, 2.0f, 2.0f, 0.0f]);
        result[25..30].should.equal([3.0f, 3.0f, 3.0f, 3.0f, 0.0f]);
    
        a.cleanup(backend);
        b.cleanup(backend);
        output.cleanup(backend);
    }
}
