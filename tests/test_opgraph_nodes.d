/**
 * Unit tests for individual OpGraph nodes.
 */
module tests.test_opgraph_nodes;

import std.stdio;
import dshould;
import backend;
import opgraph;
import tests.test_helpers;

unittest
{
    writeln("Testing OpGraph nodes...");
    auto backend = new CPUBackend();
    
    // Test ParameterNode
    {
        writeln("  Testing ParameterNode...");
        auto param = TestParam.create(backend, 10, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f]);
        auto output = TestOutput.create(backend, 10);
        
        param.node.forward(backend, output.view, []);
        
        auto result = output.download(backend);
        result[0].should.be(1.0f);
        result[9].should.be(10.0f);
        
        param.cleanup(backend);
        output.cleanup(backend);
        writeln("    ✓ ParameterNode works!");
    }
    
    // Test AddNode
    {
        writeln("  Testing AddNode...");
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
        writeln("    ✓ AddNode works!");
    }
    
    // Test MulNode
    {
        writeln("  Testing MulNode...");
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
        writeln("    ✓ MulNode works!");
    }
    
    // Test NegNode
    {
        writeln("  Testing NegNode...");
        auto a = TestParam.create(backend, 5, [1.0f, -2.0f, 3.0f, -4.0f, 5.0f]);
        auto output = TestOutput.create(backend, 5);
        
        auto neg = new NegNode();
        neg.forward(backend, output.view, [a.dataView]);
        
        auto result = output.download(backend);
        result.should.equal([-1.0f, 2.0f, -3.0f, 4.0f, -5.0f]);
        
        a.cleanup(backend);
        output.cleanup(backend);
        writeln("    ✓ NegNode works!");
    }
    
    // Test ExpNode
    {
        writeln("  Testing ExpNode...");
        auto a = TestParam.create(backend, 3, [0.0f, 1.0f, 2.0f]);
        auto output = TestOutput.create(backend, 3);
        
        auto exp = new ExpNode();
        exp.forward(backend, output.view, [a.dataView]);
        
        auto result = output.download(backend);
        import std.math : exp, approxEqual;
        result[0].should.be.approximately(exp(0.0f), 1e-5);
        result[1].should.be.approximately(exp(1.0f), 1e-5);
        result[2].should.be.approximately(exp(2.0f), 1e-5);
        
        a.cleanup(backend);
        output.cleanup(backend);
        writeln("    ✓ ExpNode works!");
    }
    
    writeln("  ✓ All OpGraph node tests passed!");
}
