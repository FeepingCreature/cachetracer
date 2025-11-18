/**
 * Test helpers and fixtures for OpGraph testing.
 */
module tests.test_helpers;

import backend;
import opgraph;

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
            // Cast to CPUBackend to access uploadFloats helper
            auto cpuBackend = cast(CPUBackend)backend;
            assert(cpuBackend !is null, "uploadFloats only works with CPUBackend");
            cpuBackend.uploadFloats(param.dataBuffer, initialData);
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
