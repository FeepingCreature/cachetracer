/**
 * Unit tests for individual OpGraph nodes.
 */
module test_opgraph_nodes;

import std.stdio;
import dshould;
import backend;
import opgraph;
import test_helpers;

@("ParameterNode forward pass")
unittest
{
    auto backend = new CPUBackend();
    auto param = TestParam.create(backend, 10, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f]);
    auto output = TestOutput.create(backend, 10);
    
    param.node.forward(backend, output.view, []);
    
    auto result = output.download(backend);
    result[0].should.be(1.0f);
    result[9].should.be(10.0f);
    
    param.cleanup(backend);
    output.cleanup(backend);
}

@("AddNode forward pass")
unittest
{
    auto backend = new CPUBackend();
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

@("MulNode forward pass")
unittest
{
    auto backend = new CPUBackend();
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

@("NegNode forward pass")
unittest
{
    auto backend = new CPUBackend();
    auto a = TestParam.create(backend, 5, [1.0f, -2.0f, 3.0f, -4.0f, 5.0f]);
    auto output = TestOutput.create(backend, 5);
    
    auto neg = new NegNode();
    neg.forward(backend, output.view, [a.dataView]);
    
    auto result = output.download(backend);
    result.should.equal([-1.0f, 2.0f, -3.0f, 4.0f, -5.0f]);
    
    a.cleanup(backend);
    output.cleanup(backend);
}

@("ExpNode forward pass")
unittest
{
    auto backend = new CPUBackend();
    auto a = TestParam.create(backend, 3, [0.0f, 1.0f, 2.0f]);
    auto output = TestOutput.create(backend, 3);
    
    auto expNode = new ExpNode();
    expNode.forward(backend, output.view, [a.dataView]);
    
    auto result = output.download(backend);
    import std.math : exp;
    result[0].should.be.approximately(exp(0.0f), error=1e-5);
    result[1].should.be.approximately(exp(1.0f), error=1e-5);
    result[2].should.be.approximately(exp(2.0f), error=1e-5);
    
    a.cleanup(backend);
    output.cleanup(backend);
}

@("SubNode forward pass")
unittest
{
    auto backend = new CPUBackend();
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

@("DivNode forward pass")
unittest
{
    auto backend = new CPUBackend();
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

@("LogNode forward pass")
unittest
{
    auto backend = new CPUBackend();
    auto a = TestParam.create(backend, 3, [1.0f, 2.718281828f, 7.389056099f]);
    auto output = TestOutput.create(backend, 3);
    
    auto logNode = new LogNode();
    logNode.forward(backend, output.view, [a.dataView]);
    
    auto result = output.download(backend);
    import std.math : log;
    result[0].should.be.approximately(0.0f, error=1e-5);
    result[1].should.be.approximately(1.0f, error=1e-5);
    result[2].should.be.approximately(2.0f, error=1e-5);
    
    a.cleanup(backend);
    output.cleanup(backend);
}

@("SqrtNode forward pass")
unittest
{
    auto backend = new CPUBackend();
    auto a = TestParam.create(backend, 4, [1.0f, 4.0f, 9.0f, 16.0f]);
    auto output = TestOutput.create(backend, 4);
    
    auto sqrtNode = new SqrtNode();
    sqrtNode.forward(backend, output.view, [a.dataView]);
    
    auto result = output.download(backend);
    result.should.equal([1.0f, 2.0f, 3.0f, 4.0f]);
    
    a.cleanup(backend);
    output.cleanup(backend);
}

@("ReluNode backward pass")
unittest
{
    auto backend = new CPUBackend();
    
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
