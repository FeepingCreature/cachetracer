/**
 * OpenGL compute shader backend implementation.
 */
module glbackend;

import backend;
import gl;
import glcontext;
import glshader;
import std.format;
import std.stdio;

/**
 * Generate element-wise operation shader source.
 * 
 * Params:
 *   operation = GLSL expression (e.g., "a + b", "-a", "exp(a)")
 *   numInputs = Number of input buffers (1 for unary, 2 for binary)
 */
private string generateElementwiseShader(string operation, size_t numInputs)
{
    string bufferDecls = "layout(std430, binding = 0) buffer Output { float data[]; } out_buf;\n";
    string uniforms = "uniform uint size;\n    uniform uint out_offset";
    string uniformDecls = "out_stride";
    
    foreach (i; 0 .. numInputs)
    {
        char letter = cast(char)('a' + i);
        bufferDecls ~= format!"    layout(std430, binding = %d) buffer Input%c { float data[]; } in_%c;\n"(
            i + 1, letter, letter);
        uniforms ~= format!", in_%c_offset"(letter);
        uniformDecls ~= format!", in_%c_stride"(letter);
    }
    uniforms ~= ";\n    uniform uint " ~ uniformDecls ~ ";\n";
    
    // Build index calculations
    string indexCalcs = "uint out_idx = out_offset + idx * out_stride;\n";
    foreach (i; 0 .. numInputs)
    {
        char letter = cast(char)('a' + i);
        indexCalcs ~= format!"        uint in_%c_idx = in_%c_offset + idx * in_%c_stride;\n"(
            letter, letter, letter);
    }
    
    // Build operation expression
    string expr = operation;
    foreach (i; 0 .. numInputs)
    {
        char letter = cast(char)('a' + i);
        import std.array : replace;
        expr = expr.replace([letter], format!"in_%c.data[in_%c_idx]"(letter, letter));
    }
    
    return format!q{#version 430
    layout(local_size_x = 256) in;
    
    %s
    %s
    void main() {
        uint idx = gl_GlobalInvocationID.x;
        if (idx >= size) return;
        
        %s
        out_buf.data[out_idx] = %s;
    }}(bufferDecls, uniforms, indexCalcs, expr);
}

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
     * Get or compile a shader for the given operation.
     */
    private ComputeShader getShader(string operation, size_t numInputs)
    {
        string key = format!"%s_%d"(operation, numInputs);
        
        if (key !in shaderCache)
        {
            string source = generateElementwiseShader(operation, numInputs);
            shaderCache[key] = new ComputeShader(context, source);
        }
        
        return shaderCache[key];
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
        assert(output.buffer.id in bufferMap);
        foreach (input; inputs)
            assert(input.buffer.id in bufferMap);
        
        auto shader = getShader(operation, inputs.length);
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
        
        // For now, assume 1D or contiguous - just use last stride
        uint outStride = output.strides.length > 0 ? cast(uint)output.strides[$ - 1] : 1;
        shader.setUniform("out_stride", outStride);
        
        foreach (i, input; inputs)
        {
            char letter = cast(char)('a' + i);
            shader.setUniform(format!"in_%c_offset"(letter), cast(uint)input.offset);
            uint inStride = input.strides.length > 0 ? cast(uint)input.strides[$ - 1] : 1;
            shader.setUniform(format!"in_%c_stride"(letter), inStride);
        }
        
        // Dispatch with 256 threads per workgroup
        const numWorkGroups = (output.totalSize() + 255) / 256;
        shader.dispatch(cast(uint) numWorkGroups);
    }
    
    // Unary operations
    void neg(TensorView output, TensorView input)
    {
        dispatchElementwise("-a", output, [input]);
    }
    
    void exp(TensorView output, TensorView input)
    {
        dispatchElementwise("exp(a)", output, [input]);
    }
    
    void log(TensorView output, TensorView input)
    {
        dispatchElementwise("log(a)", output, [input]);
    }
    
    void relu(TensorView output, TensorView input)
    {
        dispatchElementwise("max(0.0, a)", output, [input]);
    }
    
    void sqrt(TensorView output, TensorView input)
    {
        dispatchElementwise("sqrt(a)", output, [input]);
    }
    
    // Binary operations
    void add(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("a + b", output, [a, b]);
    }
    
    void mul(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("a * b", output, [a, b]);
    }
    
    void sub(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("a - b", output, [a, b]);
    }
    
    void div(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("a / b", output, [a, b]);
    }
    
    void mulMask(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise("a * (b > 0.0 ? 1.0 : 0.0)", output, [a, b]);
    }
    
    // Matrix operations
    void matmul(TensorView output, TensorView a, TensorView b)
    {
        assert(false, "matmul not implemented yet");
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

