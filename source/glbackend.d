/**
 * OpenGL compute shader backend implementation.
 */
module glbackend;

import backend;
import gl;
import glcontext;
import glshader;
import std.conv;
import std.format;
import std.stdio;


/**
 * OpenGL backend using compute shaders.
 */
class GLBackend : Backend
{
    private GLContext context;
    private GLuint[size_t] bufferMap;  // BufferID.id -> GL buffer handle
    private size_t nextID = 1;
    
    // Shader cache: operation string -> compiled shader
    private ComputeShader[string] shaderCache;
    
    this()
    {
        context = new GLContext();
    }
    
    /**
     * Get or compile a shader from source.
     */
    private ComputeShader getShader(string shaderSource)
    {
        if (shaderSource !in shaderCache)
        {
            shaderCache[shaderSource] = new ComputeShader(context, shaderSource);
        }
        
        return shaderCache[shaderSource];
    }
    
    BufferID allocate(size_t bytes)
    {
        import gl;
        
        auto id = BufferID(nextID++);
        
        GLuint buffer;
        glGenBuffers(1, &buffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, null, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        context.checkError();
        
        bufferMap[id.id] = buffer;
        return id;
    }
    
    void free(BufferID buffer)
    {
        import gl;
        
        if (buffer.id in bufferMap)
        {
            GLuint glBuffer = bufferMap[buffer.id];
            glDeleteBuffers(1, &glBuffer);
            bufferMap.remove(buffer.id);
            context.checkError();
        }
    }
    
    void upload(BufferID buffer, const ubyte[] data)
    {
        import gl;
        
        assert(buffer.id in bufferMap);
        GLuint glBuffer = bufferMap[buffer.id];
        
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, glBuffer);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, data.length, data.ptr);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        context.checkError();
    }
    
    ubyte[] download(BufferID buffer, size_t bytes)
    {
        import gl;
        
        assert(buffer.id in bufferMap);
        GLuint glBuffer = bufferMap[buffer.id];
        
        ubyte[] result = new ubyte[bytes];
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, glBuffer);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, result.ptr);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        context.checkError();
        
        return result;
    }
    
    void materialize(TensorView view)
    {
        import gl;
        // Ensure all pending GPU operations complete
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        context.checkError();
    }
    
    void zero(TensorView view)
    {
        import gl;
        
        assert(view.buffer.id in bufferMap);
        GLuint glBuffer = bufferMap[view.buffer.id];
        
        size_t byteOffset = view.offset * view.elementSize;
        size_t byteSize = view.totalSize() * view.elementSize;
        
        ubyte[] zeros = new ubyte[byteSize];
        zeros[] = 0;
        
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, glBuffer);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, byteOffset, byteSize, zeros.ptr);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        context.checkError();
    }
    
    void copy(TensorView dst, TensorView src)
    {
        // For now, use CPU path (download + upload)
        // TODO: Implement with compute shader for non-contiguous copies
        auto data = download(src.buffer, src.totalSize() * src.elementSize);
        upload(dst.buffer, data);
    }
    
    /**
     * Helper to dispatch element-wise operations.
     */
    private void dispatchElementwise(
        string operation,
        TensorView output,
        TensorView[] inputs)
    {
        import shadegen;
        
        assert(output.buffer.id in bufferMap);
        foreach (input; inputs)
            assert(input.buffer.id in bufferMap);
        
        // Generate shader using proper multi-dimensional indexing
        size_t rank = output.dims.length;
        size_t[][] inputStrides = new size_t[][inputs.length];
        foreach (i, input; inputs)
            inputStrides[i] = input.strides.dup;
        
        string shaderSource = shadegen.generateElementwiseShader(
            operation,
            rank,
            output.strides,
            inputStrides
        );
        
        auto shader = getShader(shaderSource);
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[output.buffer.id]);
        foreach (i, input; inputs)
        {
            shader.bindSSBO(cast(uint)(i + 1), bufferMap[input.buffer.id]);
        }
        
        // Set uniforms
        shader.setUniform("size", cast(uint)output.totalSize());
        shader.setUniform("out_offset", cast(uint)output.offset);
        
        // Set dimension sizes (only for rank > 1, since 1D doesn't need them)
        // Note: dim0 is never used in index calculation, so we skip it
        if (rank > 1)
        {
            foreach (i; 1 .. output.dims.length)  // Start from 1, not 0
            {
                shader.setUniform(format!"dim%d"(i), cast(uint)output.dims[i]);
            }
        }
        
        // Set input offsets
        foreach (i, input; inputs)
        {
            char letter = cast(char)('a' + i);
            shader.setUniform(format!"in_%c_offset"(letter), cast(uint)input.offset);
        }
        
        // Dispatch with 256 threads per workgroup
        const numWorkGroups = (output.totalSize() + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    // Unary operations
    void neg(TensorView output, TensorView input)
    {
        dispatchElementwise("-in_a.data[in_a_idx]", output, [input]);
    }
    
    void exp(TensorView output, TensorView input)
    {
        dispatchElementwise("exp(in_a.data[in_a_idx])", output, [input]);
    }
    
    void log(TensorView output, TensorView input)
    {
        dispatchElementwise("log(in_a.data[in_a_idx])", output, [input]);
    }
    
    void relu(TensorView output, TensorView input)
    {
        dispatchElementwise("max(0.0, in_a.data[in_a_idx])", output, [input]);
    }
    
    void sqrt(TensorView output, TensorView input)
    {
        dispatchElementwise("sqrt(in_a.data[in_a_idx])", output, [input]);
    }
    
    // Binary operations
    void add(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("in_a.data[in_a_idx] + in_b.data[in_b_idx]", output, [a, b]);
    }
    
    void mul(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("in_a.data[in_a_idx] * in_b.data[in_b_idx]", output, [a, b]);
    }
    
    void sub(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("in_a.data[in_a_idx] - in_b.data[in_b_idx]", output, [a, b]);
    }
    
    void div(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("in_a.data[in_a_idx] / in_b.data[in_b_idx]", output, [a, b]);
    }
    
    void mulMask(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("in_a.data[in_a_idx] * (in_b.data[in_b_idx] > 0.0 ? 1.0 : 0.0)", output, [a, b]);
    }
    
    // Matrix operations
    void matmul(TensorView output, TensorView a, TensorView b)
    {
        import gl;
        
        assert(output.buffer.id in bufferMap);
        assert(a.buffer.id in bufferMap);
        assert(b.buffer.id in bufferMap);
        assert(a.dims.length >= 2, "matmul requires at least 2D tensors");
        assert(b.dims.length >= 2, "matmul requires at least 2D tensors");
        assert(output.dims.length >= 2, "matmul output must be at least 2D");
        
        // Get matrix dimensions (last 2 dimensions)
        size_t M = a.dims[$ - 2];
        size_t K = a.dims[$ - 1];
        size_t N = b.dims[$ - 1];
        
        assert(b.dims[$ - 2] == K, "Inner dimensions must match");
        assert(output.dims[$ - 2] == M, "Output rows must match a rows");
        assert(output.dims[$ - 1] == N, "Output cols must match b cols");
        
        // Calculate number of batches
        size_t numBatchDims = a.dims.length - 2;
        size_t numBatches = 1;
        foreach (i; 0 .. numBatchDims)
        {
            assert(a.dims[i] == b.dims[i], "Batch dimensions must match");
            assert(output.dims[i] == a.dims[i], "Output batch dimensions must match");
            numBatches *= a.dims[i];
        }
        
        // Generate matmul shader
        string shaderSource = generateMatmulShader(numBatchDims, M, K, N);
        auto shader = getShader(shaderSource);
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[output.buffer.id]);
        shader.bindSSBO(1, bufferMap[a.buffer.id]);
        shader.bindSSBO(2, bufferMap[b.buffer.id]);
        
        // Set uniforms
        shader.setUniform("M", cast(uint)M);
        shader.setUniform("K", cast(uint)K);
        shader.setUniform("N", cast(uint)N);
        shader.setUniform("num_batches", cast(uint)numBatches);
        shader.setUniform("out_offset", cast(uint)output.offset);
        shader.setUniform("a_offset", cast(uint)a.offset);
        shader.setUniform("b_offset", cast(uint)b.offset);
        
        // Set batch dimensions
        foreach (i; 0 .. numBatchDims)
        {
            shader.setUniform(format!"batch_dim%d"(i), cast(uint)a.dims[i]);
        }
        
        // Set strides
        foreach (i; 0 .. output.dims.length)
        {
            shader.setUniform(format!"out_stride%d"(i), cast(uint)output.strides[i]);
        }
        foreach (i; 0 .. a.dims.length)
        {
            shader.setUniform(format!"a_stride%d"(i), cast(uint)a.strides[i]);
        }
        foreach (i; 0 .. b.dims.length)
        {
            shader.setUniform(format!"b_stride%d"(i), cast(uint)b.strides[i]);
        }
        
        // Dispatch: one thread per output element
        const totalOutputElements = output.totalSize();
        const numWorkGroups = (totalOutputElements + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    /**
     * Generate GLSL shader for batched matrix multiplication.
     */
    private string generateMatmulShader(size_t numBatchDims, size_t M, size_t K, size_t N)
    {
        // Generate batch dimension uniforms
        string batchDimUniforms = "";
        foreach (i; 0 .. numBatchDims)
        {
            batchDimUniforms ~= format!"uniform uint batch_dim%d;\n"(i);
        }
        
        // Generate stride uniforms
        string strideUniforms = "";
        size_t totalDims = numBatchDims + 2;
        foreach (i; 0 .. totalDims)
        {
            strideUniforms ~= format!"uniform uint out_stride%d;\n"(i);
        }
        foreach (i; 0 .. totalDims)
        {
            strideUniforms ~= format!"uniform uint a_stride%d;\n"(i);
        }
        foreach (i; 0 .. totalDims)
        {
            strideUniforms ~= format!"uniform uint b_stride%d;\n"(i);
        }
        
        // Generate batch index calculation
        string batchIndexCalc = "";
        if (numBatchDims > 0)
        {
            batchIndexCalc = "    // Calculate batch indices\n";
            batchIndexCalc ~= "    uint batch_idx = linear_idx / (M * N);\n";
            batchIndexCalc ~= "    uint batch_indices[" ~ numBatchDims.to!string ~ "];\n";
            batchIndexCalc ~= "    uint temp = batch_idx;\n";
            
            foreach_reverse (i; 0 .. numBatchDims)
            {
                batchIndexCalc ~= format!"    batch_indices[%d] = temp %% batch_dim%d;\n"(i, i);
                batchIndexCalc ~= format!"    temp /= batch_dim%d;\n"(i);
            }
            
            // Calculate batch offsets
            batchIndexCalc ~= "\n    // Calculate batch offsets\n";
            batchIndexCalc ~= "    uint a_batch_offset = a_offset;\n";
            batchIndexCalc ~= "    uint b_batch_offset = b_offset;\n";
            batchIndexCalc ~= "    uint out_batch_offset = out_offset;\n";
            
            foreach (i; 0 .. numBatchDims)
            {
                batchIndexCalc ~= format!"    a_batch_offset += batch_indices[%d] * a_stride%d;\n"(i, i);
                batchIndexCalc ~= format!"    b_batch_offset += batch_indices[%d] * b_stride%d;\n"(i, i);
                batchIndexCalc ~= format!"    out_batch_offset += batch_indices[%d] * out_stride%d;\n"(i, i);
            }
        }
        else
        {
            batchIndexCalc = "    uint a_batch_offset = a_offset;\n";
            batchIndexCalc ~= "    uint b_batch_offset = b_offset;\n";
            batchIndexCalc ~= "    uint out_batch_offset = out_offset;\n";
        }
        
        // Matrix stride indices (last 2 dimensions)
        size_t aRowStride = numBatchDims;
        size_t aColStride = numBatchDims + 1;
        size_t bRowStride = numBatchDims;
        size_t bColStride = numBatchDims + 1;
        size_t outRowStride = numBatchDims;
        size_t outColStride = numBatchDims + 1;
        
        return format!q{#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
layout(std430, binding = 1) buffer InputA { float data[]; } a_buf;
layout(std430, binding = 2) buffer InputB { float data[]; } b_buf;

uniform uint M, K, N;
uniform uint num_batches;
uniform uint out_offset, a_offset, b_offset;
%s%s
void main() {
    uint linear_idx = gl_GlobalInvocationID.x;
    uint total_elements = num_batches * M * N;
    if (linear_idx >= total_elements) return;

%s
    // Calculate matrix position within batch
    uint matrix_idx = linear_idx %% (M * N);
    uint i = matrix_idx / N;  // Row in output
    uint j = matrix_idx %% N;  // Col in output
    
    // Compute dot product: sum over k of a[i,k] * b[k,j]
    float sum = 0.0;
    for (uint k = 0; k < K; k++) {
        uint a_idx = a_batch_offset + i * a_stride%d + k * a_stride%d;
        uint b_idx = b_batch_offset + k * b_stride%d + j * b_stride%d;
        sum += a_buf.data[a_idx] * b_buf.data[b_idx];
    }
    
    uint out_idx = out_batch_offset + i * out_stride%d + j * out_stride%d;
    out_buf.data[out_idx] = sum;
}}(batchDimUniforms, strideUniforms, batchIndexCalc, 
   aRowStride, aColStride, bRowStride, bColStride, outRowStride, outColStride);
    }
    
    // Reduce operations
    void sum(TensorView output, TensorView input, size_t axis)
    {
        assert(false, "sum not implemented yet");
    }
    
    void max(TensorView output, TensorView input, size_t axis)
    {
        assert(false, "max not implemented yet");
    }
    
    void broadcast(TensorView output, TensorView input, size_t axis)
    {
        assert(false, "broadcast not implemented yet");
    }
    
    void maxBackward(TensorView gradInput, TensorView gradOutput, TensorView input, TensorView output, size_t axis)
    {
        assert(false, "maxBackward not implemented yet");
    }
    
    // Movement operations
    TensorView reshape(TensorView input, size_t[] newDims)
    {
        assert(input.isContiguous(), "Can only reshape contiguous tensors");
        
        size_t newTotal = 1;
        foreach (dim; newDims)
            newTotal *= dim;
        assert(newTotal == input.totalSize(), "Reshape must preserve total size");
        
        // Calculate new strides
        size_t[] newStrides = new size_t[newDims.length];
        if (newDims.length > 0)
        {
            newStrides[$ - 1] = 1;
            foreach_reverse (i; 0 .. newDims.length - 1)
                newStrides[i] = newStrides[i + 1] * newDims[i + 1];
        }
        
        return TensorView(
            input.buffer,
            newDims.dup,
            newStrides.idup,
            input.offset,
            input.elementSize
        );
    }
    
    TensorView permute(TensorView input, size_t[] axes)
    {
        assert(axes.length == input.dims.length);
        
        size_t[] newDims = new size_t[axes.length];
        size_t[] newStrides = new size_t[axes.length];
        
        foreach (i, axis; axes)
        {
            newDims[i] = input.dims[axis];
            newStrides[i] = input.strides[axis];
        }
        
        return TensorView(
            input.buffer,
            newDims.idup,
            newStrides.idup,
            input.offset,
            input.elementSize
        );
    }
    
    TensorView slice(TensorView input, size_t[] starts, size_t[] ends)
    {
        assert(starts.length == input.dims.length);
        assert(ends.length == input.dims.length);
        
        size_t[] newDims = new size_t[input.dims.length];
        size_t newOffset = input.offset;
        
        foreach (i; 0 .. input.dims.length)
        {
            assert(starts[i] < ends[i]);
            assert(ends[i] <= input.dims[i]);
            newDims[i] = ends[i] - starts[i];
            newOffset += starts[i] * input.strides[i];
        }
        
        return TensorView(
            input.buffer,
            newDims.idup,
            input.strides.idup,
            newOffset,
            input.elementSize
        );
    }
}

