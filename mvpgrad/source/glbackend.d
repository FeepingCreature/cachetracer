/**
 * OpenGL compute shader backend implementation.
 */
module glbackend;

import backend;
import gl;
import glcontext;
import glshader;
import shadertemplate;
import std.array : appender;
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
    private size_t[size_t] bufferSizes;  // BufferID.id -> buffer size in bytes (power of two)
    private size_t nextID = 1;
    
    // Buffer cache: power-of-two size -> list of free BufferIDs
    private BufferID[][size_t] freeList;
    
    /**
     * Round up to next power of two using bit manipulation.
     * Returns the smallest power of two >= n.
     */
    private static size_t nextPowerOfTwo(size_t n)
    {
        if (n == 0) return 1;

        // Fill all bits below the highest set bit
        n--;
        n |= n >> 1;
        n |= n >> 2;
        n |= n >> 4;
        n |= n >> 8;
        n |= n >> 16;
        n |= n >> 32;  // For 64-bit size_t
        n++;
        
        return n;
    }
    
    // Shader cache: cache key -> compiled shader
    private ComputeShader[string] shaderCache;
    
    /**
     * Create an OpenGL backend.
     * 
     * Params:
     *   useExistingContext = If true, uses an existing GL context instead of
     *                        creating a new EGL context. Useful when a window
     *                        library (GLFW, SDL) has already created a context.
     */
    this(bool useExistingContext = false)
    {
        context = new GLContext(useExistingContext);
    }

    ~this()
    {
        import core.memory : GC;
        if (!GC.inFinalizer) {
            clearCache();
            
            // Free any remaining buffers not in freelist
            import gl;
            foreach (id, glBuffer; bufferMap)
            {
                glDeleteBuffers(1, &glBuffer);
            }
            bufferMap.clear();
            bufferSizes.clear();
            
            context.__dtor();
        }
    }
    
    /**
     * Get or compile a shader, using a lightweight cache key.
     */
    private ComputeShader getShader(string cacheKey, lazy string shaderSource)
    {
        if (cacheKey !in shaderCache)
        {
            shaderCache[cacheKey] = new ComputeShader(context, shaderSource);
        }
        
        return shaderCache[cacheKey];
    }
    
    BufferID allocate(size_t bytes)
    {
        import gl;

        // Round up to next power of two for better freelist reuse
        size_t allocSize = nextPowerOfTwo(bytes);

        // Check freelist first for a cached buffer of this power-of-two size
        if (allocSize in freeList && freeList[allocSize].length > 0)
        {
            // Reuse a cached buffer
            auto id = freeList[allocSize][$-1];
            freeList[allocSize].length -= 1;
            return id;
        }

        // No cached buffer available, allocate new
        auto id = BufferID(nextID++);
        
        GLuint buffer;
        glGenBuffers(1, &buffer);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, allocSize, null, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        context.checkError();
        
        bufferMap[id.id] = buffer;
        bufferSizes[id.id] = allocSize;  // Store allocated size (power of two)
        return id;
    }
    
    void free(BufferID buffer)
    {
        assert(buffer.id in bufferMap, "Buffer ID must be in bufferMap");
        
        // Get the allocated size (which is already a power of two)
        size_t allocSize = bufferSizes[buffer.id];
        
        // Add to freelist for this power-of-two size
        freeList[allocSize] ~= buffer;
        // Note: GL buffer remains allocated in bufferMap for reuse
    }
    
    /**
     * Actually free all cached buffers.
     * Useful for cleanup and testing.
     */
    void clearCache()
    {
        import gl;
        
        // Free all buffers in freelist
        foreach (size, bufferList; freeList)
        {
            foreach (buffer; bufferList)
            {
                assert(buffer.id in bufferMap, "Buffer ID must be in bufferMap");
                
                GLuint glBuffer = bufferMap[buffer.id];
                glDeleteBuffers(1, &glBuffer);
                bufferMap.remove(buffer.id);
                bufferSizes.remove(buffer.id);
                context.checkError();
            }
        }
        freeList.clear();
    }
    
    /**
     * Get the OpenGL buffer handle for a BufferID.
     * Useful for interoperating with other OpenGL code.
     * 
     * Params:
     *   buffer = BufferID to get GL handle for
     * 
     * Returns: OpenGL buffer handle (GLuint)
     */
    GLuint getGLHandle(BufferID buffer)
    {
        assert(buffer.id in bufferMap, "Buffer ID not found in bufferMap");
        return bufferMap[buffer.id];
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
        assert(dst.totalSize() == src.totalSize(), "Copy size mismatch");
        assert(dst.elementSize == src.elementSize, "Copy element size mismatch");
        
        // Use element-wise shader to handle offsets and strides correctly
        dispatchElementwise("in_a.data[in_a_idx]", dst, [src]);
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
        
        // Use lightweight cache key instead of full shader source
        string cacheKey = format!"elementwise_%s_rank%d_out%(%d%)_in%(%(%d%)%)"(
            operation, rank, output.strides, inputStrides);
        
        auto shader = getShader(cacheKey, 
            shadegen.generateElementwiseShader(operation, rank, output.strides, inputStrides));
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
    
    void sin(TensorView output, TensorView input)
    {
        dispatchElementwise("sin(in_a.data[in_a_idx])", output, [input]);
    }
    
    void cos(TensorView output, TensorView input)
    {
        dispatchElementwise("cos(in_a.data[in_a_idx])", output, [input]);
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
        
        // Generate matmul shader with lightweight cache key
        string cacheKey = format!"matmul_batch%d_M%d_K%d_N%d"(numBatchDims, M, K, N);
        auto shader = getShader(cacheKey, generateMatmulShader(numBatchDims, M, K, N));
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
        
        // Dispatch: one thread per 4x4 output tile (64 threads per workgroup)
        const size_t tiles_M = (M + 3) / 4;
        const size_t tiles_N = (N + 3) / 4;
        const size_t totalTiles = numBatches * tiles_M * tiles_N;
        const numWorkGroups = (totalTiles + 63) / 64;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    /**
     * Generate GLSL shader for sum reduction along an axis.
     * Each thread computes one output element by summing over the reduction axis.
     */
    private string generateSumShader(size_t rank, size_t axis)
    {
        const bool scalarOutput = rank <= 1;
        
        // Build callbacks for template
        Callback[string] cb;
        
        // Loop over all input dimensions
        cb["for_dims"] = loop("i", 0, rank);
        
        // Loop over output dimensions (one fewer than input)
        cb["for_out_dims"] = loop("i", 0, rank > 0 ? rank - 1 : 0);
        
        // Loop over dimensions in reverse, skipping axis (for index decomposition)
        cb["for_decomp"] = (string content, Callbacks cbs) {
            auto result = appender!string;
            size_t outDim = 0;
            foreach_reverse (i; 0 .. rank)
            {
                if (i == axis) continue;
                result ~= processTemplate(content, cbs.merge([
                    "i": val(i),
                    "out_dim": val(outDim),
                    "is_last": when(outDim == rank - 2),
                    "not_last": when(outDim != rank - 2)
                ]));
                outDim++;
            }
            return result.data;
        };
        
        // Loop over dimensions for output index calc, skipping axis
        cb["for_out_idx"] = (string content, Callbacks cbs) {
            auto result = appender!string;
            size_t outDim = 0;
            foreach (i; 0 .. rank)
            {
                if (i == axis) continue;
                result ~= processTemplate(content, cbs.merge([
                    "i": val(i),
                    "out_dim": val(outDim)
                ]));
                outDim++;
            }
            return result.data;
        };
        
        // Loop over dimensions for input index calc, with axis handling
        cb["for_in_idx"] = (string content, Callbacks cbs) {
            auto result = appender!string;
            size_t outDim = 0;
            foreach (i; 0 .. rank)
            {
                result ~= processTemplate(content, cbs.merge([
                    "i": val(i),
                    "is_axis": when(i == axis),
                    "not_axis": when(i != axis),
                    "out_dim": val(outDim)
                ]));
                if (i != axis) outDim++;
            }
            return result.data;
        };
        
        // Loop for output size calculation (multiply all dims except axis)
        cb["for_size"] = (string content, Callbacks cbs) {
            auto result = appender!string;
            foreach (i; 0 .. rank)
            {
                if (i == axis) continue;
                result ~= processTemplate(content, cbs.merge(["i": val(i)]));
            }
            return result.data;
        };
        
        // Conditionals
        cb["if_scalar"] = when(scalarOutput);
        cb["if_not_scalar"] = when(!scalarOutput);
        cb["out_rank"] = val(rank - 1);
        
        return dedent(processTemplate(q{
            #version 430
            layout(local_size_x = 256) in;

            layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
            layout(std430, binding = 1) buffer Input { float data[]; } in_buf;

            uniform uint out_offset, in_offset;
            uniform uint axis_size;
            %{for_dims uniform uint in_dim%{i%};
            %}%{for_out_dims uniform uint out_stride%{i%};
            %}%{for_dims uniform uint in_stride%{i%};
            %}
            void main() {
                uint linear_idx = gl_GlobalInvocationID.x;
                // Total output elements (input size / axis_size)
                uint total_output = 1;
            %{for_size     total_output *= in_dim%{i%};
            %}
                if (linear_idx >= total_output) return;

            %{if_scalar     // Scalar output - no index decomposition needed
                uint out_idx = out_offset;
            %}%{if_not_scalar     // Decompose output linear index
                uint out_indices[%{out_rank%}];
                uint temp = linear_idx;
            %{for_decomp %{is_last     out_indices[%{out_dim%}] = temp;
            %}%{not_last     out_indices[%{out_dim%}] = temp % in_dim%{i%};
                temp /= in_dim%{i%};
            %}%}
                // Calculate output buffer index
                uint out_idx = out_offset%{for_out_idx  + out_indices[%{out_dim%}] * out_stride%{out_dim%}%};
            %}
                // Sum over reduction axis
                float sum = 0.0;
                for (uint k = 0; k < axis_size; k++) {
                    uint in_idx = in_offset%{for_in_idx %{is_axis  + k * in_stride%{i%}%}%{not_axis  + out_indices[%{out_dim%}] * in_stride%{i%}%}%};
                    sum += in_buf.data[in_idx];
                }

                out_buf.data[out_idx] = sum;
            }
        }, cb));
    }
    
    /**
     * Generate GLSL shader for max reduction along an axis.
     */
    private string generateMaxShader(size_t rank, size_t axis)
    {
        // Very similar to sum, but use max instead of sum
        string dimUniforms = "";
        foreach (i; 0 .. rank)
        {
            dimUniforms ~= format!"uniform uint in_dim%d;\n"(i);
        }
        
        string strideUniforms = "";
        foreach (i; 0 .. rank - 1)
        {
            strideUniforms ~= format!"uniform uint out_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint in_stride%d;\n"(i);
        }
        
        string indexDecomp = "";
        string outIndexCalc = "";
        size_t outDim = 0;  // Declare outside block - needed later for maxLoop
        const bool scalarOutput = rank - 1 == 0;
        
        if (scalarOutput)
        {
            // Scalar output: no index decomposition needed
            indexDecomp = "    // Scalar output - no index decomposition needed\n";
            outIndexCalc = "    uint out_idx = out_offset;\n";
        }
        else
        {
            indexDecomp = "    // Decompose output linear index\n";
            indexDecomp ~= "    uint out_indices[" ~ (rank - 1).to!string ~ "];\n";
            indexDecomp ~= "    uint temp = linear_idx;\n";
            
            outDim = 0;
            foreach_reverse (i; 0 .. rank)
            {
                if (i == axis) continue;
                
                if (outDim == rank - 2)
                {
                    indexDecomp ~= format!"    out_indices[%d] = temp;\n"(outDim);
                }
                else
                {
                    indexDecomp ~= format!"    out_indices[%d] = temp %% in_dim%d;\n"(outDim, i);
                    indexDecomp ~= format!"    temp /= in_dim%d;\n"(i);
                }
                outDim++;
            }
            
            outIndexCalc = "    uint out_idx = out_offset";
            outDim = 0;
            foreach (i; 0 .. rank)
            {
                if (i == axis) continue;
                outIndexCalc ~= format!" + out_indices[%d] * out_stride%d"(outDim, outDim);
                outDim++;
            }
            outIndexCalc ~= ";\n";
        }
        
        string maxLoop = "    // Max over reduction axis\n";
        maxLoop ~= "    float max_val = -1.0 / 0.0;  // -infinity\n";
        maxLoop ~= "    for (uint k = 0; k < axis_size; k++) {\n";
        maxLoop ~= "        uint in_idx = in_offset";
        
        outDim = 0;
        foreach (i; 0 .. rank)
        {
            if (i == axis)
            {
                maxLoop ~= " + k * in_stride" ~ i.to!string;
            }
            else
            {
                maxLoop ~= format!" + out_indices[%d] * in_stride%d"(outDim, i);
                outDim++;
            }
        }
        maxLoop ~= ";\n";
        maxLoop ~= "        max_val = max(max_val, in_buf.data[in_idx]);\n";
        maxLoop ~= "    }\n";
        
        return format!q{#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
layout(std430, binding = 1) buffer Input { float data[]; } in_buf;

uniform uint out_offset, in_offset;
uniform uint axis_size;
%s%s
void main() {
    uint linear_idx = gl_GlobalInvocationID.x;
    uint total_output = 1;
%s
    if (linear_idx >= total_output) return;

%s%s%s
    out_buf.data[out_idx] = max_val;
}}(dimUniforms, strideUniforms,
   generateOutputSizeCalc(rank, axis),
   indexDecomp, outIndexCalc, maxLoop);
    }
    
    /**
     * Generate GLSL shader for broadcast operation.
     * Each thread computes one output element by reading from the corresponding input element.
     */
    private string generateBroadcastShader(size_t rank, size_t axis)
    {
        string dimUniforms = "";
        // Skip dim0 - not used in index calculation
        foreach (i; 1 .. rank)
        {
            dimUniforms ~= format!"uniform uint out_dim%d;\n"(i);
        }
        
        string strideUniforms = "";
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint out_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank - 1)  // Input has one fewer dimension
        {
            strideUniforms ~= format!"uniform uint in_stride%d;\n"(i);
        }
        
        // Decompose output linear index
        string indexDecomp = "    // Decompose output linear index\n";
        indexDecomp ~= "    uint out_indices[" ~ rank.to!string ~ "];\n";
        indexDecomp ~= "    uint temp = linear_idx;\n";
        
        foreach_reverse (i; 0 .. rank)
        {
            if (i == 0)
            {
                // First dimension: remainder after dividing by all others
                indexDecomp ~= format!"    out_indices[%d] = temp;\n"(i);
            }
            else
            {
                // Other dimensions: modulo then divide
                indexDecomp ~= format!"    out_indices[%d] = temp %% out_dim%d;\n"(i, i);
                indexDecomp ~= format!"    temp /= out_dim%d;\n"(i);
            }
        }
        
        // Calculate output index
        string outIndexCalc = "    uint out_idx = out_offset";
        foreach (i; 0 .. rank)
        {
            outIndexCalc ~= format!" + out_indices[%d] * out_stride%d"(i, i);
        }
        outIndexCalc ~= ";\n";
        
        // Calculate input index (skip broadcast axis)
        string inIndexCalc = "    uint in_idx = in_offset";
        size_t inDim = 0;
        foreach (i; 0 .. rank)
        {
            if (i == axis) continue;  // Skip broadcast axis
            inIndexCalc ~= format!" + out_indices[%d] * in_stride%d"(i, inDim);
            inDim++;
        }
        inIndexCalc ~= ";\n";
        
        return format!q{#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
layout(std430, binding = 1) buffer Input { float data[]; } in_buf;

uniform uint out_offset, in_offset;
uniform uint total_size;
%s%s
void main() {
    uint linear_idx = gl_GlobalInvocationID.x;
    if (linear_idx >= total_size) return;

%s%s%s
    out_buf.data[out_idx] = in_buf.data[in_idx];
}}(dimUniforms, strideUniforms, indexDecomp, outIndexCalc, inIndexCalc);
    }
    
    /**
     * Generate GLSL shader for max backward operation.
     * Sets gradient where input == max output.
     */
    private string generateMaxBackwardShader(size_t rank, size_t axis)
    {
        string dimUniforms = "";
        // Skip dim0 - not used in index calculation
        foreach (i; 1 .. rank)
        {
            dimUniforms ~= format!"uniform uint in_dim%d;\n"(i);
        }
        
        string strideUniforms = "";
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint grad_in_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank - 1)  // grad_out has one fewer dimension
        {
            strideUniforms ~= format!"uniform uint grad_out_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint in_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank - 1)  // output has one fewer dimension
        {
            strideUniforms ~= format!"uniform uint out_stride%d;\n"(i);
        }
        
        // Decompose input linear index
        string indexDecomp = "    // Decompose input linear index\n";
        indexDecomp ~= "    uint in_indices[" ~ rank.to!string ~ "];\n";
        indexDecomp ~= "    uint temp = linear_idx;\n";
        
        foreach_reverse (i; 0 .. rank)
        {
            if (i == 0)
            {
                // First dimension: remainder after dividing by all others
                indexDecomp ~= format!"    in_indices[%d] = temp;\n"(i);
            }
            else
            {
                // Other dimensions: modulo then divide
                indexDecomp ~= format!"    in_indices[%d] = temp %% in_dim%d;\n"(i, i);
                indexDecomp ~= format!"    temp /= in_dim%d;\n"(i);
            }
        }
        
        // Calculate input indices
        string gradInIndexCalc = "    uint grad_in_idx = grad_in_offset";
        foreach (i; 0 .. rank)
        {
            gradInIndexCalc ~= format!" + in_indices[%d] * grad_in_stride%d"(i, i);
        }
        gradInIndexCalc ~= ";\n";
        
        string inIndexCalc = "    uint in_idx = in_offset";
        foreach (i; 0 .. rank)
        {
            inIndexCalc ~= format!" + in_indices[%d] * in_stride%d"(i, i);
        }
        inIndexCalc ~= ";\n";
        
        // Calculate output indices (skip reduction axis)
        string outIndexCalc = "    uint out_idx = out_offset";
        string gradOutIndexCalc = "    uint grad_out_idx = grad_out_offset";
        size_t outDim = 0;
        foreach (i; 0 .. rank)
        {
            if (i == axis) continue;
            outIndexCalc ~= format!" + in_indices[%d] * out_stride%d"(i, outDim);
            gradOutIndexCalc ~= format!" + in_indices[%d] * grad_out_stride%d"(i, outDim);
            outDim++;
        }
        outIndexCalc ~= ";\n";
        gradOutIndexCalc ~= ";\n";
        
        return format!q{#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer GradInput { float data[]; } grad_in_buf;
layout(std430, binding = 1) buffer GradOutput { float data[]; } grad_out_buf;
layout(std430, binding = 2) buffer Input { float data[]; } in_buf;
layout(std430, binding = 3) buffer Output { float data[]; } out_buf;

uniform uint grad_in_offset, grad_out_offset, in_offset, out_offset;
uniform uint total_size;
%s%s
void main() {
    uint linear_idx = gl_GlobalInvocationID.x;
    if (linear_idx >= total_size) return;

%s%s%s%s%s
    // Set gradient if this element is the max
    if (in_buf.data[in_idx] == out_buf.data[out_idx]) {
        grad_in_buf.data[grad_in_idx] = grad_out_buf.data[grad_out_idx];
    }
}}(dimUniforms, strideUniforms, indexDecomp, gradInIndexCalc, inIndexCalc, outIndexCalc, gradOutIndexCalc);
    }
    
    
    /**
     * Helper to generate output size calculation for reduction operations.
     */
    private string generateOutputSizeCalc(size_t rank, size_t axis)
    {
        string code = "";
        foreach (i; 0 .. rank)
        {
            if (i != axis)
            {
                code ~= format!"    total_output *= in_dim%d;\n"(i);
            }
        }
        return code;
    }
    
    /**
     * Generate GLSL shader for concat operation.
     * Concatenates two tensors along a specified axis.
     */
    private string generateConcatShader(size_t rank, size_t axis)
    {
        string dimUniforms = "";
        foreach (i; 1 .. rank)
        {
            dimUniforms ~= format!"uniform uint out_dim%d;\n"(i);
        }
        
        string strideUniforms = "";
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint out_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint a_stride%d;\n"(i);
        }
        foreach (i; 0 .. rank)
        {
            strideUniforms ~= format!"uniform uint b_stride%d;\n"(i);
        }
        
        // Decompose output linear index
        string indexDecomp = "    // Decompose output linear index\n";
        indexDecomp ~= "    uint out_indices[" ~ rank.to!string ~ "];\n";
        indexDecomp ~= "    uint temp = linear_idx;\n";
        
        foreach_reverse (i; 0 .. rank)
        {
            if (i == 0)
            {
                indexDecomp ~= format!"    out_indices[%d] = temp;\n"(i);
            }
            else
            {
                indexDecomp ~= format!"    out_indices[%d] = temp %% out_dim%d;\n"(i, i);
                indexDecomp ~= format!"    temp /= out_dim%d;\n"(i);
            }
        }
        
        // Calculate output index
        string outIndexCalc = "    uint out_idx = out_offset";
        foreach (i; 0 .. rank)
        {
            outIndexCalc ~= format!" + out_indices[%d] * out_stride%d"(i, i);
        }
        outIndexCalc ~= ";\n";
        
        // Determine which input to read from based on axis position
        string inputSelect = format!"    // Select input based on position on concat axis\n";
        inputSelect ~= format!"    if (out_indices[%d] < a_size_on_axis) {\n"(axis);
        inputSelect ~= "        // Read from a\n";
        inputSelect ~= "        uint a_idx = a_offset";
        foreach (i; 0 .. rank)
        {
            inputSelect ~= format!" + out_indices[%d] * a_stride%d"(i, i);
        }
        inputSelect ~= ";\n";
        inputSelect ~= "        out_buf.data[out_idx] = a_buf.data[a_idx];\n";
        inputSelect ~= "    } else {\n";
        inputSelect ~= "        // Read from b (offset index by a_size_on_axis)\n";
        inputSelect ~= "        uint b_indices[" ~ rank.to!string ~ "];\n";
        foreach (i; 0 .. rank)
        {
            if (i == axis)
            {
                inputSelect ~= format!"        b_indices[%d] = out_indices[%d] - a_size_on_axis;\n"(i, i);
            }
            else
            {
                inputSelect ~= format!"        b_indices[%d] = out_indices[%d];\n"(i, i);
            }
        }
        inputSelect ~= "        uint b_idx = b_offset";
        foreach (i; 0 .. rank)
        {
            inputSelect ~= format!" + b_indices[%d] * b_stride%d"(i, i);
        }
        inputSelect ~= ";\n";
        inputSelect ~= "        out_buf.data[out_idx] = b_buf.data[b_idx];\n";
        inputSelect ~= "    }\n";
        
        return format!q{#version 430
layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
layout(std430, binding = 1) buffer InputA { float data[]; } a_buf;
layout(std430, binding = 2) buffer InputB { float data[]; } b_buf;

uniform uint out_offset, a_offset, b_offset;
uniform uint total_size;
uniform uint a_size_on_axis;
%s%s
void main() {
    uint linear_idx = gl_GlobalInvocationID.x;
    if (linear_idx >= total_size) return;

%s%s%s
}}(dimUniforms, strideUniforms, indexDecomp, outIndexCalc, inputSelect);
    }
    
    /**
     * Generate GLSL shader for batched matrix multiplication.
     * Uses 4x4 tiling with mat4 for hardware-accelerated matrix ops.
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
        
        // Generate batch index calculation (from tile index)
        string batchIndexCalc = "";
        if (numBatchDims > 0)
        {
            batchIndexCalc = "    // Calculate batch indices from tile index\n";
            batchIndexCalc ~= "    uint batch_idx = tile_idx / (tiles_M * tiles_N);\n";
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
layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer Output { float data[]; } out_buf;
layout(std430, binding = 1) buffer InputA { float data[]; } a_buf;
layout(std430, binding = 2) buffer InputB { float data[]; } b_buf;

uniform uint M, K, N;
uniform uint num_batches;
uniform uint out_offset, a_offset, b_offset;
%s%s

// Load a 4x4 tile from A starting at (row, col)
// mat4 is column-major: mat[col][row]
// We load so that matA[k][r] = A[row+r, col+k]
mat4 loadTileA(uint batch_offset, uint row, uint col, uint a_row_stride, uint a_col_stride) {
    mat4 tile = mat4(0.0);
    for (uint dk = 0; dk < 4; dk++) {
        for (uint r = 0; r < 4; r++) {
            uint i = row + r;
            uint k = col + dk;
            if (i < M && k < K) {
                tile[dk][r] = a_buf.data[batch_offset + i * a_row_stride + k * a_col_stride];
            }
        }
    }
    return tile;
}

// Load a 4x4 tile from B starting at (row, col)
// We load so that matB[c][k] = B[row+k, col+c]
mat4 loadTileB(uint batch_offset, uint row, uint col, uint b_row_stride, uint b_col_stride) {
    mat4 tile = mat4(0.0);
    for (uint c = 0; c < 4; c++) {
        for (uint dk = 0; dk < 4; dk++) {
            uint k = row + dk;
            uint j = col + c;
            if (k < K && j < N) {
                tile[c][dk] = b_buf.data[batch_offset + k * b_row_stride + j * b_col_stride];
            }
        }
    }
    return tile;
}

void main() {
    uint tile_idx = gl_GlobalInvocationID.x;
    
    // Number of 4x4 tiles in output
    uint tiles_M = (M + 3) / 4;
    uint tiles_N = (N + 3) / 4;
    uint total_tiles = num_batches * tiles_M * tiles_N;
    
    if (tile_idx >= total_tiles) return;

%s
    // Calculate tile position within batch
    uint tile_in_batch = tile_idx %% (tiles_M * tiles_N);
    uint tile_i = tile_in_batch / tiles_N;
    uint tile_j = tile_in_batch %% tiles_N;
    
    // Output tile position in elements
    uint out_row = tile_i * 4;
    uint out_col = tile_j * 4;
    
    // Accumulate result using mat4 multiplication
    mat4 result = mat4(0.0);
    
    // Tile over K dimension in steps of 4
    uint tiles_K = (K + 3) / 4;
    for (uint tk = 0; tk < tiles_K; tk++) {
        mat4 tileA = loadTileA(a_batch_offset, out_row, tk * 4, a_stride%d, a_stride%d);
        mat4 tileB = loadTileB(b_batch_offset, tk * 4, out_col, b_stride%d, b_stride%d);
        result += tileA * tileB;  // Hardware-accelerated 4x4 matmul
    }
    
    // Write result tile to output (with bounds checking for edge tiles)
    for (uint c = 0; c < 4; c++) {
        for (uint r = 0; r < 4; r++) {
            uint i = out_row + r;
            uint j = out_col + c;
            if (i < M && j < N) {
                out_buf.data[out_batch_offset + i * out_stride%d + j * out_stride%d] = result[c][r];
            }
        }
    }
}}(batchDimUniforms, strideUniforms, batchIndexCalc, 
   aRowStride, aColStride, bRowStride, bColStride, outRowStride, outColStride);
    }
    
    // Reduce operations
    void sum(TensorView output, TensorView input, size_t axis)
    {
        import gl;
        
        assert(output.buffer.id in bufferMap);
        assert(input.buffer.id in bufferMap);
        assert(axis < input.dims.length, "Axis out of bounds");
        
        // Validate output shape
        assert(output.dims.length == input.dims.length - 1, "Output should have one fewer dimension");
        size_t outIdx = 0;
        foreach (i; 0 .. input.dims.length)
        {
            if (i != axis)
            {
                assert(output.dims[outIdx] == input.dims[i], "Output shape mismatch");
                outIdx++;
            }
        }
        
        // Zero output first
        zero(output);
        
        // Generate reduction shader with lightweight cache key
        string cacheKey = format!"sum_rank%d_axis%d"(input.dims.length, axis);
        auto shader = getShader(cacheKey, generateSumShader(input.dims.length, axis));
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[output.buffer.id]);
        shader.bindSSBO(1, bufferMap[input.buffer.id]);
        
        // Set uniforms
        shader.setUniform("out_offset", cast(uint)output.offset);
        shader.setUniform("in_offset", cast(uint)input.offset);
        shader.setUniform("axis_size", cast(uint)input.dims[axis]);
        
        // Set dimension sizes (skip dim0 - not used in shader)
        foreach (i; 1 .. input.dims.length)
        {
            shader.setUniform(format!"in_dim%d"(i), cast(uint)input.dims[i]);
        }
        
        // Set strides
        foreach (i; 0 .. output.dims.length)
        {
            shader.setUniform(format!"out_stride%d"(i), cast(uint)output.strides[i]);
        }
        foreach (i; 0 .. input.dims.length)
        {
            shader.setUniform(format!"in_stride%d"(i), cast(uint)input.strides[i]);
        }
        
        // Dispatch: one thread per output element (at least 1 for scalar)
        const size_t totalElems = output.totalSize() > 0 ? output.totalSize() : 1;
        const numWorkGroups = (totalElems + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    void max(TensorView output, TensorView input, size_t axis)
    {
        import gl;
        
        assert(output.buffer.id in bufferMap);
        assert(input.buffer.id in bufferMap);
        assert(axis < input.dims.length, "Axis out of bounds");
        
        // Validate output shape
        assert(output.dims.length == input.dims.length - 1, "Output should have one fewer dimension");
        size_t outIdx = 0;
        foreach (i; 0 .. input.dims.length)
        {
            if (i != axis)
            {
                assert(output.dims[outIdx] == input.dims[i], "Output shape mismatch");
                outIdx++;
            }
        }
        
        // Initialize output to -infinity
        float[] negInf = new float[output.totalSize()];
        negInf[] = -float.infinity;
        upload(output.buffer, cast(const ubyte[])negInf);
        
        // Generate reduction shader with lightweight cache key
        string cacheKey = format!"max_rank%d_axis%d"(input.dims.length, axis);
        auto shader = getShader(cacheKey, generateMaxShader(input.dims.length, axis));
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[output.buffer.id]);
        shader.bindSSBO(1, bufferMap[input.buffer.id]);
        
        // Set uniforms
        shader.setUniform("out_offset", cast(uint)output.offset);
        shader.setUniform("in_offset", cast(uint)input.offset);
        shader.setUniform("axis_size", cast(uint)input.dims[axis]);
        
        // Set dimension sizes (skip dim0 - not used in shader)
        foreach (i; 1 .. input.dims.length)
        {
            shader.setUniform(format!"in_dim%d"(i), cast(uint)input.dims[i]);
        }
        
        // Set strides
        foreach (i; 0 .. output.dims.length)
        {
            shader.setUniform(format!"out_stride%d"(i), cast(uint)output.strides[i]);
        }
        foreach (i; 0 .. input.dims.length)
        {
            shader.setUniform(format!"in_stride%d"(i), cast(uint)input.strides[i]);
        }
        
        // Dispatch: one thread per output element (at least 1 for scalar)
        const size_t totalElems = output.totalSize() > 0 ? output.totalSize() : 1;
        const numWorkGroups = (totalElems + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    void broadcast(TensorView output, TensorView input, size_t axis)
    {
        import gl;
        
        assert(output.buffer.id in bufferMap);
        assert(input.buffer.id in bufferMap);
        assert(axis < output.dims.length, "Axis out of bounds");
        
        // Validate input shape
        assert(input.dims.length == output.dims.length - 1, "Input should have one fewer dimension");
        size_t inIdx = 0;
        foreach (i; 0 .. output.dims.length)
        {
            if (i != axis)
            {
                assert(input.dims[inIdx] == output.dims[i], "Shape mismatch");
                inIdx++;
            }
        }
        
        // Generate broadcast shader with lightweight cache key
        string cacheKey = format!"broadcast_rank%d_axis%d"(output.dims.length, axis);
        auto shader = getShader(cacheKey, generateBroadcastShader(output.dims.length, axis));
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[output.buffer.id]);
        shader.bindSSBO(1, bufferMap[input.buffer.id]);
        
        // Set uniforms
        shader.setUniform("out_offset", cast(uint)output.offset);
        shader.setUniform("in_offset", cast(uint)input.offset);
        shader.setUniform("total_size", cast(uint)output.totalSize());
        
        // Set dimension sizes (skip dim0 - not used in shader)
        foreach (i; 1 .. output.dims.length)
        {
            shader.setUniform(format!"out_dim%d"(i), cast(uint)output.dims[i]);
        }
        
        // Set strides
        foreach (i; 0 .. output.dims.length)
        {
            shader.setUniform(format!"out_stride%d"(i), cast(uint)output.strides[i]);
        }
        foreach (i; 0 .. input.dims.length)
        {
            shader.setUniform(format!"in_stride%d"(i), cast(uint)input.strides[i]);
        }
        
        // Dispatch: one thread per output element
        const numWorkGroups = (output.totalSize() + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    void maxBackward(TensorView gradInput, TensorView gradOutput, TensorView input, TensorView output, size_t axis)
    {
        import gl;
        
        assert(gradInput.buffer.id in bufferMap);
        assert(gradOutput.buffer.id in bufferMap);
        assert(input.buffer.id in bufferMap);
        assert(output.buffer.id in bufferMap);
        assert(axis < input.dims.length, "Axis out of bounds");
        
        // Zero gradient input first
        zero(gradInput);
        
        // Generate maxBackward shader with lightweight cache key
        string cacheKey = format!"maxBackward_rank%d_axis%d"(input.dims.length, axis);
        auto shader = getShader(cacheKey, generateMaxBackwardShader(input.dims.length, axis));
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[gradInput.buffer.id]);
        shader.bindSSBO(1, bufferMap[gradOutput.buffer.id]);
        shader.bindSSBO(2, bufferMap[input.buffer.id]);
        shader.bindSSBO(3, bufferMap[output.buffer.id]);
        
        // Set uniforms
        shader.setUniform("grad_in_offset", cast(uint)gradInput.offset);
        shader.setUniform("grad_out_offset", cast(uint)gradOutput.offset);
        shader.setUniform("in_offset", cast(uint)input.offset);
        shader.setUniform("out_offset", cast(uint)output.offset);
        shader.setUniform("total_size", cast(uint)input.totalSize());
        
        // Set dimension sizes (skip dim0 - not used in shader)
        foreach (i; 1 .. input.dims.length)
        {
            shader.setUniform(format!"in_dim%d"(i), cast(uint)input.dims[i]);
        }
        
        // Set strides
        foreach (i; 0 .. gradInput.dims.length)
        {
            shader.setUniform(format!"grad_in_stride%d"(i), cast(uint)gradInput.strides[i]);
        }
        foreach (i; 0 .. gradOutput.dims.length)
        {
            shader.setUniform(format!"grad_out_stride%d"(i), cast(uint)gradOutput.strides[i]);
        }
        foreach (i; 0 .. input.dims.length)
        {
            shader.setUniform(format!"in_stride%d"(i), cast(uint)input.strides[i]);
        }
        foreach (i; 0 .. output.dims.length)
        {
            shader.setUniform(format!"out_stride%d"(i), cast(uint)output.strides[i]);
        }
        
        // Dispatch: one thread per input element
        const numWorkGroups = (input.totalSize() + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
    }
    
    void concat(TensorView output, TensorView a, TensorView b, size_t axis)
    {
        import gl;
        
        assert(output.buffer.id in bufferMap);
        assert(a.buffer.id in bufferMap);
        assert(b.buffer.id in bufferMap);
        assert(axis < a.dims.length, "Axis out of bounds");
        assert(a.dims.length == b.dims.length, "Tensors must have same rank");
        assert(a.dims.length == output.dims.length, "Output must have same rank as inputs");
        
        // Validate dimensions match (except concat axis)
        foreach (i; 0 .. a.dims.length)
        {
            if (i != axis)
            {
                assert(a.dims[i] == b.dims[i], format!"Dimension %d must match"(i));
                assert(output.dims[i] == a.dims[i], format!"Output dimension %d must match"(i));
            }
        }
        assert(output.dims[axis] == a.dims[axis] + b.dims[axis], "Output concat dimension must be sum");
        
        // Generate concat shader with lightweight cache key
        string cacheKey = format!"concat_rank%d_axis%d"(a.dims.length, axis);
        auto shader = getShader(cacheKey, generateConcatShader(a.dims.length, axis));
        shader.use();
        
        // Bind buffers
        shader.bindSSBO(0, bufferMap[output.buffer.id]);
        shader.bindSSBO(1, bufferMap[a.buffer.id]);
        shader.bindSSBO(2, bufferMap[b.buffer.id]);
        
        // Set uniforms
        shader.setUniform("out_offset", cast(uint)output.offset);
        shader.setUniform("a_offset", cast(uint)a.offset);
        shader.setUniform("b_offset", cast(uint)b.offset);
        shader.setUniform("total_size", cast(uint)output.totalSize());
        shader.setUniform("a_size_on_axis", cast(uint)a.dims[axis]);
        
        // Set dimension sizes (skip dim0 - not used in shader)
        foreach (i; 1 .. output.dims.length)
        {
            shader.setUniform(format!"out_dim%d"(i), cast(uint)output.dims[i]);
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
        const numWorkGroups = (output.totalSize() + 255) / 256;
        shader.dispatch(cast(uint)numWorkGroups);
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

