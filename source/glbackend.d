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
 * OpenGL backend using compute shaders.
 */
class GLBackend : Backend
{
    private GLContext context;
    private GLuint[size_t] bufferMap;  // BufferID.id -> GL buffer handle
    private size_t nextID = 1;
    
    // Compiled shaders
    private ComputeShader addShader;
    private ComputeShader mulShader;
    private ComputeShader negShader;
    
    this()
    {
        context = new GLContext();
        
        // Compile shaders
        addShader = new ComputeShader(context, ADD_SHADER_SOURCE);
        mulShader = new ComputeShader(context, MUL_SHADER_SOURCE);
        negShader = new ComputeShader(context, NEG_SHADER_SOURCE);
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
    
    // Helper to dispatch element-wise operations
    private void dispatchElementwise(
        ComputeShader shader,
        TensorView output,
        TensorView[] inputs)
    {
        assert(output.buffer.id in bufferMap);
        foreach (input; inputs)
            assert(input.buffer.id in bufferMap);
        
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
        dispatchElementwise(negShader, output, [input]);
    }
    
    void exp(TensorView output, TensorView input)
    {
        assert(false, "exp not implemented yet");
    }
    
    void log(TensorView output, TensorView input)
    {
        assert(false, "log not implemented yet");
    }
    
    void relu(TensorView output, TensorView input)
    {
        assert(false, "relu not implemented yet");
    }
    
    void sqrt(TensorView output, TensorView input)
    {
        assert(false, "sqrt not implemented yet");
    }
    
    // Binary operations
    void add(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise(addShader, output, [a, b]);
    }
    
    void mul(TensorView output, TensorView a, TensorView b)
    {
        dispatchElementwise(mulShader, output, [a, b]);
    }
    
    void sub(TensorView output, TensorView a, TensorView b)
    {
        assert(false, "sub not implemented yet");
    }
    
    void div(TensorView output, TensorView a, TensorView b)
    {
        assert(false, "div not implemented yet");
    }
    
    void mulMask(TensorView output, TensorView a, TensorView b)
    {
        assert(false, "mulMask not implemented yet");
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

// Shader source code - explicit implementations

enum ADD_SHADER_SOURCE = q{
    #version 430
    layout(local_size_x = 256) in;
    
    layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
    layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
    layout(std430, binding = 2) buffer InputB { float data[]; } in_b;
    
    uniform uint size;
    uniform uint out_offset, in_a_offset, in_b_offset;
    uniform uint out_stride, in_a_stride, in_b_stride;
    
    void main() {
        uint idx = gl_GlobalInvocationID.x;
        if (idx >= size) return;
        
        uint out_idx = out_offset + idx * out_stride;
        uint in_a_idx = in_a_offset + idx * in_a_stride;
        uint in_b_idx = in_b_offset + idx * in_b_stride;
        
        out_buf.data[out_idx] = in_a.data[in_a_idx] + in_b.data[in_b_idx];
    }
};

enum MUL_SHADER_SOURCE = q{
    #version 430
    layout(local_size_x = 256) in;
    
    layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
    layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
    layout(std430, binding = 2) buffer InputB { float data[]; } in_b;
    
    uniform uint size;
    uniform uint out_offset, in_a_offset, in_b_offset;
    uniform uint out_stride, in_a_stride, in_b_stride;
    
    void main() {
        uint idx = gl_GlobalInvocationID.x;
        if (idx >= size) return;
        
        uint out_idx = out_offset + idx * out_stride;
        uint in_a_idx = in_a_offset + idx * in_a_stride;
        uint in_b_idx = in_b_offset + idx * in_b_stride;
        
        out_buf.data[out_idx] = in_a.data[in_a_idx] * in_b.data[in_b_idx];
    }
};

enum NEG_SHADER_SOURCE = q{
    #version 430
    layout(local_size_x = 256) in;
    
    layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
    layout(std430, binding = 1) buffer InputA { float data[]; } in_a;
    
    uniform uint size;
    uniform uint out_offset, in_a_offset;
    uniform uint out_stride, in_a_stride;
    
    void main() {
        uint idx = gl_GlobalInvocationID.x;
        if (idx >= size) return;
        
        uint out_idx = out_offset + idx * out_stride;
        uint in_a_idx = in_a_offset + idx * in_a_stride;
        
        out_buf.data[out_idx] = -in_a.data[in_a_idx];
    }
};
