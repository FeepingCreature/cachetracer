/**
 * Test helpers and fixtures for OpGraph testing.
 */
module test_helpers;

import backend;
import opgraph;

/**
 * Generate canonical test data: [1.0, 2.0, 3.0, ..., n]
 * Useful for creating predictable test inputs.
 */
float[] canonicalData(size_t n)
{
    float[] data = new float[n];
    foreach (i; 0 .. n)
        data[i] = cast(float)(i + 1);
    return data;
}

/**
 * Test fixture for creating parameter nodes with less boilerplate.
 */
struct TestParam
{
    ParameterNode node;
    BufferID dataBuffer;
    BufferID gradBuffer;
    TensorView dataView;
    TensorView gradView;
    
    static TestParam create(Backend backend, size_t size, float[] initialData = null)
    {
        TestParam param;
        param.dataBuffer = backend.allocate(size * float.sizeof);
        param.gradBuffer = backend.allocate(size * float.sizeof);
        
        param.dataView = TensorView(
            param.dataBuffer,
            [size].idup,
            [1UL].idup,
            0,
            float.sizeof
        );
        param.gradView = TensorView(
            param.gradBuffer,
            [size].idup,
            [1UL].idup,
            0,
            float.sizeof
        );
        
        if (initialData !is null)
        {
            backend.uploadFloats(param.dataBuffer, initialData);
        }
        else
        {
            // Use canonical data by default: [1.0, 2.0, 3.0, ...]
            backend.uploadFloats(param.dataBuffer, canonicalData(size));
        }
        backend.zero(param.gradView);
        
        param.node = new ParameterNode(param.dataView, param.gradView);
        return param;
    }
    
    void cleanup(Backend backend)
    {
        backend.free(dataBuffer);
        backend.free(gradBuffer);
    }
    
    float[] downloadData(Backend backend)
    {
        return cast(float[])backend.download(dataBuffer, dataView.totalSize() * float.sizeof);
    }
    
    float[] downloadGrad(Backend backend)
    {
        return cast(float[])backend.download(gradBuffer, gradView.totalSize() * float.sizeof);
    }
}

/**
 * Test fixture for creating output buffers.
 */
struct TestOutput
{
    BufferID buffer;
    TensorView view;
    
    static TestOutput create(Backend backend, size_t size)
    {
        TestOutput output;
        output.buffer = backend.allocate(size * float.sizeof);
        output.view = TensorView(
            output.buffer,
            [size].idup,
            [1UL].idup,
            0,
            float.sizeof
        );
        return output;
    }
    
    void cleanup(Backend backend)
    {
        backend.free(buffer);
    }
    
    float[] download(Backend backend)
    {
        return cast(float[])backend.download(buffer, view.totalSize() * float.sizeof);
    }
}

/**
 * Helper to test a simple unary operation forward pass.
 * Reduces boilerplate for operations that don't need backward testing.
 */
void testUnaryOp(OpNode)(Backend backend, const float[] input, const float[] expected)
{
    import dshould;
    
    auto a = TestParam.create(backend, input.length, input.dup);
    auto output = TestOutput.create(backend, input.length);
    
    auto op = new OpNode();
    op.forward(backend, output.view, [a.dataView]);
    
    auto result = output.download(backend);
    result.should.equal(expected);
    
    a.cleanup(backend);
    output.cleanup(backend);
}

/**
 * Helper to test a simple unary operation forward pass with approximate comparison.
 */
void testUnaryOpApprox(OpNode)(Backend backend, const float[] input, const float[] expected, double error_ = 1e-5)
{
    import dshould;
    
    auto a = TestParam.create(backend, input.length, input.dup);
    auto output = TestOutput.create(backend, input.length);
    
    auto op = new OpNode();
    op.forward(backend, output.view, [a.dataView]);
    
    auto result = output.download(backend);
    foreach (i; 0 .. result.length)
    {
        result[i].should.be.approximately(expected[i], error=error_);
    }
    
    a.cleanup(backend);
    output.cleanup(backend);
}
